#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May  1 20:17:56 2026

@author: vladipopova
"""

"""
Implicit differentiation with 8 feature-wise lambdas on kin8nm.

This script compares:
    1. Implicit bilevel optimisation with 8 feature-wise hyperparameters
    2. Random search with 8 feature-wise hyperparameters
    3. Grid search with one shared scalar lambda

Dataset used:
    kin8nm robot-arm kinematics dataset from OpenML.

Academic basis:
    - Implicit / approximate-gradient hyperparameter optimisation:
        Pedregosa (2016), "Hyperparameter Optimization with Approximate Gradient"

    - Bilevel hyperparameter learning framework:
        Bennett et al. (2008)
        Franceschi et al. (2018)

    - Random search:
        Bergstra and Bengio (2012)

    - Grid search:
        Classical hyperparameter tuning baseline discussed in
        Hastie, Tibshirani and Friedman (2009).

Mathematical idea:
    Instead of using one scalar regularisation hyperparameter,

        lambda ||w||^2,

    this experiment uses feature-wise regularisation,

        sum_j lambda_j w_j^2,

    giving 8 hyperparameters for the 8 kin8nm input features.

    The lower-level ridge solution is

        w*(lambda) = (X^T X + diag(lambda))^(-1) X^T y.

    The upper-level validation loss is differentiated through this
    lower-level solution with respect to the lambda vector.
"""

import os
import time
import numpy as np
import pandas as pd
import torch

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



# Project paths


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)



# Loading the data


def load_kin8nm(random_state=42):
    """
    Loads kin8nm from OpenML.

    Split:
        60% training
        20% validation
        20% testing
    """

    data = fetch_openml(data_id=189, as_frame=False)

    X = data.data.astype(np.float32)
    y = data.target.astype(np.float32).reshape(-1, 1)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=random_state
    )

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train = scaler_X.fit_transform(X_train)
    X_val = scaler_X.transform(X_val)
    X_test = scaler_X.transform(X_test)

    y_train = scaler_y.fit_transform(y_train)
    y_val = scaler_y.transform(y_val)
    y_test = scaler_y.transform(y_test)

    def to_tensor(array):
        return torch.tensor(array, dtype=torch.float32)

    return (
        to_tensor(X_train),
        to_tensor(y_train),
        to_tensor(X_val),
        to_tensor(y_val),
        to_tensor(X_test),
        to_tensor(y_test),
    )



# Ridge regression utilities


def mse(X, y, w):
    predictions = X @ w
    return torch.mean((predictions - y) ** 2)


def ridge_closed_form_vector_lambda(X_train, y_train, lambda_vec):
    """
    Ridge regression with feature-wise regularisation:

        min_w ||Xw - y||^2 + sum_j lambda_j w_j^2

    Closed form:

        w = (X^T X + diag(lambda_vec))^(-1) X^T y

    This is used for evaluating the selected lambda values.
    """

    A = X_train.T @ X_train + torch.diag(lambda_vec)
    b = X_train.T @ y_train

    w = torch.linalg.solve(A, b)

    return w


def ridge_closed_form_scalar_lambda(X_train, y_train, lambda_value):
    """
    Standard ridge regression with one shared scalar lambda.
    """

    p = X_train.shape[1]
    lambda_vec = torch.ones(p, dtype=torch.float32) * float(lambda_value)

    return ridge_closed_form_vector_lambda(X_train, y_train, lambda_vec)


def differentiable_ridge_solution_vector_lambda(X_train, y_train, log_lambda_vec):
    """
    Differentiable lower-level ridge solution.

    lambda_j = exp(log_lambda_j), ensuring all lambda_j > 0.

    PyTorch differentiates through torch.linalg.solve, allowing the
    validation loss to be differentiated with respect to the vector of
    log-lambdas.

    This implements the implicit differentiation idea in the ridge setting,
    because w*(lambda) is defined by the lower-level optimality system:

        (X^T X + diag(lambda)) w = X^T y.
    """

    lambda_vec = torch.exp(log_lambda_vec)

    A = X_train.T @ X_train + torch.diag(lambda_vec)
    b = X_train.T @ y_train

    w_star = torch.linalg.solve(A, b)

    return w_star



# Implicit bilevel optimisation


def implicit_bilevel_optimisation(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    outer_steps=150,
    outer_lr=0.01
):
    """
    Implicit bilevel optimisation with 8 feature-wise lambdas.

    Lower-level problem:
        solve feature-wise ridge regression exactly.

    Upper-level problem:
        update lambda vector to minimise validation loss.

    Compared with unrolled differentiation, this avoids differentiating
    through a finite training trajectory. Instead, the validation loss is
    differentiated through the closed-form lower-level solution.
    """

    p = X_train.shape[1]

    log_lambda_vec = torch.zeros(p, dtype=torch.float32, requires_grad=True)

    optimiser = torch.optim.Adam([log_lambda_vec], lr=outer_lr)

    history = []
    start_time = time.time()

    for outer_iter in range(outer_steps):

        optimiser.zero_grad()

        w_star = differentiable_ridge_solution_vector_lambda(
            X_train,
            y_train,
            log_lambda_vec
        )

        val_loss = mse(X_val, y_val, w_star)

        val_loss.backward()
        optimiser.step()

        with torch.no_grad():
            lambda_vec = torch.exp(log_lambda_vec).detach()
            test_loss = mse(X_test, y_test, w_star).item()

        row = {
            "outer_iteration": outer_iter,
            "validation_loss": val_loss.item(),
            "test_loss_during_optimisation": test_loss
        }

        for j in range(p):
            row[f"lambda_{j+1}"] = lambda_vec[j].item()

        history.append(row)

        if outer_iter % 10 == 0:
            print(
                f"Outer iter {outer_iter:03d} | "
                f"val loss = {val_loss.item():.6f} | "
                f"test loss = {test_loss:.6f}"
            )

    runtime = time.time() - start_time
    final_lambda_vec = torch.exp(log_lambda_vec).detach()

    return final_lambda_vec, history, runtime



# Grid search baseline


def grid_search_scalar_lambda(X_train, y_train, X_val, y_val, lambda_grid):
    """
    Scalar grid search baseline.

    Important:
        Full grid search over 8 lambdas is computationally infeasible.
        Therefore this baseline searches over a single shared lambda applied
        to all features.

    This represents classical scalar ridge regularisation.
    """

    best_lambda = None
    best_val_loss = float("inf")
    history = []

    start_time = time.time()

    for lambda_value in lambda_grid:

        w = ridge_closed_form_scalar_lambda(X_train, y_train, lambda_value)
        val_loss = mse(X_val, y_val, w).item()

        history.append({
            "lambda": float(lambda_value),
            "validation_loss": val_loss
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_lambda = float(lambda_value)

    runtime = time.time() - start_time

    return best_lambda, best_val_loss, history, runtime



# Random search baseline


def random_search_vector_lambda(
    X_train,
    y_train,
    X_val,
    y_val,
    n_samples=100,
    low=-6,
    high=2,
    random_state=42
):
    """
    Random search over 8 feature-wise lambdas.

    Each lambda_j is sampled independently from a log-uniform distribution:

        lambda_j ~ 10^Uniform(low, high)

    This is the fairer black-box comparison to bilevel optimisation because
    both methods are selecting 8 hyperparameters.
    """

    rng = np.random.default_rng(random_state)

    p = X_train.shape[1]

    best_lambda_vec = None
    best_val_loss = float("inf")
    history = []

    start_time = time.time()

    for sample_idx in range(n_samples):

        lambda_np = 10 ** rng.uniform(low, high, size=p)
        lambda_vec = torch.tensor(lambda_np, dtype=torch.float32)

        w = ridge_closed_form_vector_lambda(X_train, y_train, lambda_vec)
        val_loss = mse(X_val, y_val, w).item()

        row = {
            "sample": sample_idx,
            "validation_loss": val_loss
        }

        for j in range(p):
            row[f"lambda_{j+1}"] = lambda_vec[j].item()

        history.append(row)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_lambda_vec = lambda_vec.detach().clone()

    runtime = time.time() - start_time

    return best_lambda_vec, best_val_loss, history, runtime



# Main experiment


def run_experiment():

    print("\nLoading kin8nm dataset...\n")

    X_train, y_train, X_val, y_val, X_test, y_test = load_kin8nm()

    p = X_train.shape[1]

    print("Dataset loaded.")
    print(f"Training samples:   {X_train.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")
    print(f"Test samples:       {X_test.shape[0]}")
    print(f"Number of features: {p}")
    print(f"Number of lambdas:  {p}")

    
    # Implicit bilevel optimisation


    print("\nRunning implicit bilevel optimisation with 8 lambdas...\n")

    implicit_lambda_vec, implicit_history, implicit_runtime = implicit_bilevel_optimisation(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        outer_steps=150,
        outer_lr=0.01
    )

    implicit_w = ridge_closed_form_vector_lambda(
        X_train,
        y_train,
        implicit_lambda_vec
    )

    implicit_val_loss = mse(X_val, y_val, implicit_w).item()
    implicit_test_loss = mse(X_test, y_test, implicit_w).item()

    
    # Grid search
    

    print("\nRunning scalar grid search baseline...\n")

    lambda_grid = np.logspace(-6, 2, 40)

    grid_lambda, grid_val_loss, grid_history, grid_runtime = grid_search_scalar_lambda(
        X_train,
        y_train,
        X_val,
        y_val,
        lambda_grid
    )

    grid_w = ridge_closed_form_scalar_lambda(
        X_train,
        y_train,
        grid_lambda
    )

    grid_test_loss = mse(X_test, y_test, grid_w).item()


    # Random search


    print("\nRunning 8-dimensional random search baseline...\n")

    random_lambda_vec, random_val_loss, random_history, random_runtime = random_search_vector_lambda(
        X_train,
        y_train,
        X_val,
        y_val,
        n_samples=100,
        low=-6,
        high=2,
        random_state=42
    )

    random_w = ridge_closed_form_vector_lambda(
        X_train,
        y_train,
        random_lambda_vec
    )

    random_test_loss = mse(X_test, y_test, random_w).item()


    # Summary table


    summary_rows = []

    implicit_row = {
        "dataset": "kin8nm",
        "model": "featurewise_ridge",
        "method": "implicit_bilevel_8_lambda",
        "num_hyperparameters": p,
        "validation_loss": implicit_val_loss,
        "test_loss": implicit_test_loss,
        "runtime_seconds": implicit_runtime
    }

    for j in range(p):
        implicit_row[f"lambda_{j+1}"] = implicit_lambda_vec[j].item()

    summary_rows.append(implicit_row)

    grid_row = {
        "dataset": "kin8nm",
        "model": "scalar_ridge",
        "method": "grid_search_scalar_lambda",
        "num_hyperparameters": 1,
        "validation_loss": grid_val_loss,
        "test_loss": grid_test_loss,
        "runtime_seconds": grid_runtime
    }

    for j in range(p):
        grid_row[f"lambda_{j+1}"] = grid_lambda

    summary_rows.append(grid_row)

    random_row = {
        "dataset": "kin8nm",
        "model": "featurewise_ridge",
        "method": "random_search_8_lambda",
        "num_hyperparameters": p,
        "validation_loss": random_val_loss,
        "test_loss": random_test_loss,
        "runtime_seconds": random_runtime
    }

    for j in range(p):
        random_row[f"lambda_{j+1}"] = random_lambda_vec[j].item()

    summary_rows.append(random_row)

    summary = pd.DataFrame(summary_rows)


    # Saving results


    summary_path = os.path.join(
        RESULTS_DIR,
        "kin8nm_8lambda_implicit_grid_random_summary.csv"
    )

    implicit_history_path = os.path.join(
        RESULTS_DIR,
        "kin8nm_8lambda_implicit_history.csv"
    )

    grid_history_path = os.path.join(
        RESULTS_DIR,
        "kin8nm_8lambda_grid_history_from_implicit.csv"
    )

    random_history_path = os.path.join(
        RESULTS_DIR,
        "kin8nm_8lambda_random_history_from_implicit.csv"
    )

    summary.to_csv(summary_path, index=False)
    pd.DataFrame(implicit_history).to_csv(implicit_history_path, index=False)
    pd.DataFrame(grid_history).to_csv(grid_history_path, index=False)
    pd.DataFrame(random_history).to_csv(random_history_path, index=False)

  
    # Print final results


    print("\nFinal summary:\n")
    print(summary)

    print("\nSelected lambda values:")

    print("\nImplicit bilevel 8 lambdas:")
    print(implicit_lambda_vec)

    print("\nGrid scalar lambda:")
    print(grid_lambda)

    print("\nRandom search 8 lambdas:")
    print(random_lambda_vec)

    print("\nSaved files:")
    print(summary_path)
    print(implicit_history_path)
    print(grid_history_path)
    print(random_history_path)


if __name__ == "__main__":
    run_experiment()