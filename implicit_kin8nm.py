#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May  1 18:52:38 2026

@author: vladipopova
"""

"""
Implicit differentiation for bilevel hyperparameter learning on kin8nm.

This script compares:
    1. Implicit bilevel optimisation
    2. Grid search
    3. Random search

Dataset:
    kin8nm robot-arm kinematics regression dataset from OpenML.

Academic basis:
    - Implicit / approximate-gradient hyperparameter optimisation:
        Pedregosa (2016), "Hyperparameter Optimization with Approximate Gradient"

    - Grid/random search baselines:
        Hastie, Tibshirani and Friedman (2009)
        Bergstra and Bengio (2012)

This implementation uses the closed-form ridge regression solution and differentiates
through the solution using PyTorch automatic differentiation. This is a practical
implementation of the implicit idea for a convex lower-level problem.
"""

import os
import time
import numpy as np
import pandas as pd
import torch

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



# 1. Project paths


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)



# 2. Data loading and preprocessing


def load_kin8nm(random_state=42):
    """
    Loads kin8nm from OpenML.

    Data split:
        - 60% training
        - 20% validation
        - 20% testing

    Training data:
        Used for the lower-level optimisation problem.

    Validation data:
        Used for the upper-level hyperparameter optimisation problem.

    Test data:
        Used only at the end to evaluate final generalisation performance.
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

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train = x_scaler.fit_transform(X_train)
    X_val = x_scaler.transform(X_val)
    X_test = x_scaler.transform(X_test)

    y_train = y_scaler.fit_transform(y_train)
    y_val = y_scaler.transform(y_val)
    y_test = y_scaler.transform(y_test)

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



# 3. Ridge regression utilities


def ridge_closed_form(X_train, y_train, lambda_value):
    """
    Non-differentiable closed-form ridge regression solution.

    Used for grid search and random search baselines:

        w(lambda) = (X^T X + lambda I)^(-1) X^T y
    """

    n_features = X_train.shape[1]
    identity = torch.eye(n_features, dtype=torch.float32)

    A = X_train.T @ X_train + lambda_value * identity
    b = X_train.T @ y_train

    w = torch.linalg.solve(A, b)
    return w


def differentiable_ridge_solution(X_train, y_train, log_lambda):
    """
    Differentiable ridge regression solution.

    This is the lower-level solution:

        w*(lambda) = (X^T X + lambda I)^(-1) X^T y

    where lambda = exp(log_lambda).

    PyTorch can differentiate through torch.linalg.solve, so the upper-level
    validation loss can be differentiated with respect to log_lambda.
    """

    lambda_value = torch.exp(log_lambda)

    n_features = X_train.shape[1]
    identity = torch.eye(n_features, dtype=torch.float32)

    A = X_train.T @ X_train + lambda_value * identity
    b = X_train.T @ y_train

    w_star = torch.linalg.solve(A, b)

    return w_star


def mse(X, y, w):
    """
    Mean squared error.
    """

    predictions = X @ w
    return torch.mean((predictions - y) ** 2)



# 4. Black-box baseline methods


def grid_search(X_train, y_train, X_val, y_val, lambda_grid):
    """
    Grid search baseline.

    For each candidate lambda:
        - train ridge regression using the closed-form solution
        - evaluate validation loss
        - choose lambda with the lowest validation loss

    This is a black-box baseline because it only observes:
        lambda -> validation loss
    and does not use hypergradients.
    """

    best_lambda = None
    best_val_loss = float("inf")
    results = []

    for lambda_value in lambda_grid:
        lambda_value = float(lambda_value)

        w = ridge_closed_form(X_train, y_train, lambda_value)
        val_loss = mse(X_val, y_val, w).item()

        results.append({
            "lambda": lambda_value,
            "validation_loss": val_loss
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_lambda = lambda_value

    return best_lambda, best_val_loss, results


def random_search(
    X_train,
    y_train,
    X_val,
    y_val,
    n_samples=40,
    low=-6,
    high=2,
    random_state=42
):
    """
    Random search baseline.

    Lambdas are sampled log-uniformly from:

        10^low to 10^high

    This follows the common practice that regularisation strengths
    should be searched across several orders of magnitude.
    """

    rng = np.random.default_rng(random_state)
    sampled_lambdas = 10 ** rng.uniform(low, high, size=n_samples)

    best_lambda = None
    best_val_loss = float("inf")
    results = []

    for lambda_value in sampled_lambdas:
        lambda_value = float(lambda_value)

        w = ridge_closed_form(X_train, y_train, lambda_value)
        val_loss = mse(X_val, y_val, w).item()

        results.append({
            "lambda": lambda_value,
            "validation_loss": val_loss
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_lambda = lambda_value

    return best_lambda, best_val_loss, results



# 5. Implicit bilevel optimisation


def implicit_bilevel_optimisation(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    outer_steps=100,
    outer_lr=0.05
):
    """
    Implicit bilevel optimisation for ridge regression.

    Lower-level problem:
        solve ridge regression exactly for w*(lambda)

    Upper-level problem:
        update lambda to minimise validation loss L_val(w*(lambda))

    Although PyTorch differentiates through the linear solve automatically,
    this corresponds to implicit differentiation in this convex ridge setting,
    because w*(lambda) is defined through the optimality condition:

        (X^T X + lambda I) w = X^T y
    """

    log_lambda = torch.tensor(0.0, requires_grad=True)
    optimiser = torch.optim.Adam([log_lambda], lr=outer_lr)

    history = []
    start_time = time.time()

    for outer_iter in range(outer_steps):

        optimiser.zero_grad()

        # Exact lower-level solution
        w_star = differentiable_ridge_solution(X_train, y_train, log_lambda)

        # Upper-level validation objective
        val_loss = mse(X_val, y_val, w_star)

        # Hypergradient computation:
        # d L_val(w*(lambda)) / d lambda
        val_loss.backward()

        optimiser.step()

        with torch.no_grad():
            current_lambda = torch.exp(log_lambda).item()
            current_val_loss = val_loss.item()
            current_test_loss = mse(X_test, y_test, w_star).item()

        history.append({
            "outer_iteration": outer_iter,
            "lambda": current_lambda,
            "validation_loss": current_val_loss,
            "test_loss_during_optimisation": current_test_loss
        })

        if outer_iter % 10 == 0:
            print(
                f"Outer iter {outer_iter:03d} | "
                f"lambda = {current_lambda:.6f} | "
                f"val loss = {current_val_loss:.6f} | "
                f"test loss = {current_test_loss:.6f}"
            )

    runtime = time.time() - start_time

    return log_lambda.detach(), history, runtime



# 6. Main experiment


def run_experiment():

    print("\nLoading kin8nm dataset...\n")

    X_train, y_train, X_val, y_val, X_test, y_test = load_kin8nm()

    print("Dataset loaded.")
    print(f"Training samples:   {X_train.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")
    print(f"Test samples:       {X_test.shape[0]}")
    print(f"Number of features: {X_train.shape[1]}")


    # Implicit bilevel method
   

    print("\nRunning implicit bilevel optimisation...\n")

    log_lambda, implicit_history, implicit_runtime = implicit_bilevel_optimisation(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        outer_steps=100,
        outer_lr=0.05
    )

    implicit_lambda = torch.exp(log_lambda).item()

    implicit_final_w = ridge_closed_form(X_train, y_train, implicit_lambda)
    implicit_final_val_loss = mse(X_val, y_val, implicit_final_w).item()
    implicit_final_test_loss = mse(X_test, y_test, implicit_final_w).item()

 
    # Grid search baseline
   

    print("\nRunning grid search...\n")

    lambda_grid = np.logspace(-6, 2, 40)

    grid_lambda, grid_val_loss, grid_history = grid_search(
        X_train,
        y_train,
        X_val,
        y_val,
        lambda_grid
    )

    grid_w = ridge_closed_form(X_train, y_train, grid_lambda)
    grid_test_loss = mse(X_test, y_test, grid_w).item()


    # Random search baseline


    print("\nRunning random search...\n")

    random_lambda, random_val_loss, random_history = random_search(
        X_train,
        y_train,
        X_val,
        y_val,
        n_samples=40,
        low=-6,
        high=2,
        random_state=42
    )

    random_w = ridge_closed_form(X_train, y_train, random_lambda)
    random_test_loss = mse(X_test, y_test, random_w).item()

  
    # Saving results


    summary = pd.DataFrame([
        {
            "dataset": "kin8nm",
            "method": "implicit_bilevel",
            "selected_lambda": implicit_lambda,
            "validation_loss": implicit_final_val_loss,
            "test_loss": implicit_final_test_loss,
            "runtime_seconds": implicit_runtime
        },
        {
            "dataset": "kin8nm",
            "method": "grid_search",
            "selected_lambda": grid_lambda,
            "validation_loss": grid_val_loss,
            "test_loss": grid_test_loss,
            "runtime_seconds": None
        },
        {
            "dataset": "kin8nm",
            "method": "random_search",
            "selected_lambda": random_lambda,
            "validation_loss": random_val_loss,
            "test_loss": random_test_loss,
            "runtime_seconds": None
        }
    ])

    output_path = os.path.join(RESULTS_DIR, "implicit_kin8nm_summary.csv")
    summary.to_csv(output_path, index=False)

    implicit_history_df = pd.DataFrame(implicit_history)
    implicit_history_path = os.path.join(RESULTS_DIR, "implicit_kin8nm_history.csv")
    implicit_history_df.to_csv(implicit_history_path, index=False)

    grid_history_df = pd.DataFrame(grid_history)
    grid_history_path = os.path.join(RESULTS_DIR, "grid_kin8nm_history_from_implicit.csv")
    grid_history_df.to_csv(grid_history_path, index=False)

    random_history_df = pd.DataFrame(random_history)
    random_history_path = os.path.join(RESULTS_DIR, "random_kin8nm_history_from_implicit.csv")
    random_history_df.to_csv(random_history_path, index=False)

    print("\nFinal summary:\n")
    print(summary)

    print(f"\nSaved summary to:\n{output_path}")
    print(f"Saved implicit history to:\n{implicit_history_path}")
    print(f"Saved grid history to:\n{grid_history_path}")
    print(f"Saved random history to:\n{random_history_path}")


if __name__ == "__main__":
    run_experiment()
    
    
    
    
    