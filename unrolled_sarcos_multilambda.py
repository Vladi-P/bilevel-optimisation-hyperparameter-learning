#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May  1 20:25:38 2026

@author: vladipopova
"""

"""
Unrolled bilevel optimisation with 21 feature-wise lambdas on SARCOS.

This script compares:
    1. Unrolled bilevel optimisation with 21 feature-wise hyperparameters
    2. Random search with 21 feature-wise hyperparameters
    3. Grid search with one shared scalar lambda

Dataset:
    SARCOS inverse dynamics robot-arm dataset.

Academic basis:
    - Unrolled bilevel optimisation:
        Maclaurin, Duvenaud and Adams (2015)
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

    giving 21 hyperparameters for the 21 SARCOS input features.

    The unrolled method approximates the lower-level solution using
    finite gradient descent steps and differentiates the validation loss
    through these steps.
"""

import os
import time
import numpy as np
import pandas as pd
import torch
import scipy.io

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



# 1. Project paths


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)



# 2. SARCOS data loading


def load_sarcos(random_state=42, target_index=21, use_subset=True, subset_size=8000):
    """
    Loads SARCOS inverse dynamics data.

    Required files in data/raw:
        - sarcos_inv.mat
        - sarcos_inv_test.mat

    Inputs:
        first 21 columns

    Target:
        target_index column.
        target_index=21 corresponds to the first torque output.

    The subset option is included because unrolled bilevel optimisation
    can become expensive on the full SARCOS training set.
    """

    train_path = os.path.join(DATA_RAW_DIR, "sarcos_inv.mat")
    test_path = os.path.join(DATA_RAW_DIR, "sarcos_inv_test.mat")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Missing file: {train_path}")

    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Missing file: {test_path}")

    train_mat = scipy.io.loadmat(train_path)
    test_mat = scipy.io.loadmat(test_path)

    print("Training .mat keys:", train_mat.keys())
    print("Test .mat keys:", test_mat.keys())

    train_data = train_mat["sarcos_inv"]
    test_data = test_mat["sarcos_inv_test"]

    X_full = train_data[:, :21].astype(np.float32)
    y_full = train_data[:, target_index].astype(np.float32).reshape(-1, 1)

    X_test = test_data[:, :21].astype(np.float32)
    y_test = test_data[:, target_index].astype(np.float32).reshape(-1, 1)

    if use_subset:
        rng = np.random.default_rng(random_state)
        subset_indices = rng.choice(
            X_full.shape[0],
            size=min(subset_size, X_full.shape[0]),
            replace=False
        )
        X_full = X_full[subset_indices]
        y_full = y_full[subset_indices]

    X_train, X_val, y_train, y_val = train_test_split(
        X_full,
        y_full,
        test_size=0.2,
        random_state=random_state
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



# 3. Ridge utilities


def mse(X, y, w):
    predictions = X @ w
    return torch.mean((predictions - y) ** 2)


def ridge_closed_form_vector_lambda(X_train, y_train, lambda_vec):
    """
    Ridge regression with feature-wise regularisation:

        min_w ||Xw - y||^2 + sum_j lambda_j w_j^2

    Closed form:

        w = (X^T X + diag(lambda_vec))^(-1) X^T y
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



# 4. Lower-level and upper-level objectives


def lower_level_loss(X_train, y_train, w, log_lambda_vec):
    """
    Lower-level objective:

        L_train(w, lambda)
        = MSE_train(w) + sum_j lambda_j w_j^2

    log_lambda_vec is optimised so that lambda_j = exp(log_lambda_j) > 0.
    """

    lambda_vec = torch.exp(log_lambda_vec)

    train_mse = mse(X_train, y_train, w)
    regularisation = torch.sum(lambda_vec * (w.squeeze() ** 2))

    return train_mse + regularisation



# 5. Unrolled bilevel optimisation


def unrolled_bilevel_optimisation(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    inner_steps=50,
    outer_steps=80,
    inner_lr=0.01,
    outer_lr=0.05
):
    """
    Unrolled bilevel optimisation with 21 feature-wise lambdas.

    Lower level:
        approximate w*(lambda) by finite gradient descent steps.

    Upper level:
        update lambda vector to minimise validation loss.

    This follows the unrolled hypergradient approach, where the
    validation loss is differentiated through the optimisation trajectory:

        w_0 -> w_1 -> ... -> w_T.
    """

    p = X_train.shape[1]

    log_lambda_vec = torch.zeros(p, dtype=torch.float32, requires_grad=True)
    outer_optimiser = torch.optim.Adam([log_lambda_vec], lr=outer_lr)

    history = []
    start_time = time.time()

    for outer_iter in range(outer_steps):

        outer_optimiser.zero_grad()

        w = torch.zeros((p, 1), dtype=torch.float32, requires_grad=True)

        # Unroll lower-level gradient descent
        for _ in range(inner_steps):
            inner_loss = lower_level_loss(X_train, y_train, w, log_lambda_vec)

            grad_w = torch.autograd.grad(
                inner_loss,
                w,
                create_graph=True
            )[0]

            w = w - inner_lr * grad_w

        # Upper-level validation loss
        val_loss = mse(X_val, y_val, w)

        val_loss.backward()
        outer_optimiser.step()

        with torch.no_grad():
            lambda_vec = torch.exp(log_lambda_vec).detach()
            test_loss = mse(X_test, y_test, w).item()

        row = {
            "outer_iteration": outer_iter,
            "validation_loss": val_loss.item(),
            "test_loss_during_unroll": test_loss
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



# 6. Grid search baseline


def grid_search_scalar_lambda(X_train, y_train, X_val, y_val, lambda_grid):
    """
    Scalar grid search baseline.

    Full grid search over 21 feature-wise lambdas is computationally
    infeasible. Therefore, this baseline searches over one shared scalar
    lambda applied to all features.

    This represents the classical scalar ridge regularisation approach.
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



# 7. Random search baseline


def random_search_vector_lambda(
    X_train,
    y_train,
    X_val,
    y_val,
    n_samples=150,
    low=-6,
    high=2,
    random_state=42
):
    """
    Random search over 21 feature-wise lambdas.

    Each lambda_j is sampled independently from a log-uniform distribution:

        lambda_j ~ 10^Uniform(low, high)

    This is the fairer black-box comparison to bilevel optimisation because
    both methods are selecting 21 hyperparameters.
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



# 8. Main experiment


def run_experiment():

    print("\nLoading SARCOS dataset...\n")

    X_train, y_train, X_val, y_val, X_test, y_test = load_sarcos(
        random_state=42,
        target_index=21,
        use_subset=True,
        subset_size=8000
    )

    p = X_train.shape[1]

    print("\nDataset loaded.")
    print(f"Training samples:   {X_train.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")
    print(f"Test samples:       {X_test.shape[0]}")
    print(f"Number of features: {p}")
    print(f"Number of lambdas:  {p}")

    # --------------------------------------------------------
    # Unrolled bilevel optimisation
    # --------------------------------------------------------

    print("\nRunning unrolled bilevel optimisation with 21 lambdas...\n")

    bilevel_lambda_vec, bilevel_history, bilevel_runtime = unrolled_bilevel_optimisation(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        inner_steps=50,
        outer_steps=80,
        inner_lr=0.01,
        outer_lr=0.05
    )

    # Final evaluation using exact ridge solution with learned lambda vector
    bilevel_w = ridge_closed_form_vector_lambda(
        X_train,
        y_train,
        bilevel_lambda_vec
    )

    bilevel_val_loss = mse(X_val, y_val, bilevel_w).item()
    bilevel_test_loss = mse(X_test, y_test, bilevel_w).item()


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


    print("\nRunning 21-dimensional random search baseline...\n")

    random_lambda_vec, random_val_loss, random_history, random_runtime = random_search_vector_lambda(
        X_train,
        y_train,
        X_val,
        y_val,
        n_samples=150,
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

    bilevel_row = {
        "dataset": "SARCOS",
        "model": "featurewise_ridge",
        "method": "unrolled_bilevel_21_lambda",
        "num_hyperparameters": p,
        "validation_loss": bilevel_val_loss,
        "test_loss": bilevel_test_loss,
        "runtime_seconds": bilevel_runtime
    }

    for j in range(p):
        bilevel_row[f"lambda_{j+1}"] = bilevel_lambda_vec[j].item()

    summary_rows.append(bilevel_row)

    grid_row = {
        "dataset": "SARCOS",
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
        "dataset": "SARCOS",
        "model": "featurewise_ridge",
        "method": "random_search_21_lambda",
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
        "sarcos_21lambda_unrolled_grid_random_summary.csv"
    )

    bilevel_history_path = os.path.join(
        RESULTS_DIR,
        "sarcos_21lambda_unrolled_history.csv"
    )

    grid_history_path = os.path.join(
        RESULTS_DIR,
        "sarcos_21lambda_grid_history.csv"
    )

    random_history_path = os.path.join(
        RESULTS_DIR,
        "sarcos_21lambda_random_history.csv"
    )

    summary.to_csv(summary_path, index=False)
    pd.DataFrame(bilevel_history).to_csv(bilevel_history_path, index=False)
    pd.DataFrame(grid_history).to_csv(grid_history_path, index=False)
    pd.DataFrame(random_history).to_csv(random_history_path, index=False)

   
    # Printing final results
  

    print("\nFinal summary:\n")
    print(summary)

    print("\nSelected lambda values:")

    print("\nUnrolled bilevel 21 lambdas:")
    print(bilevel_lambda_vec)

    print("\nGrid scalar lambda:")
    print(grid_lambda)

    print("\nRandom search 21 lambdas:")
    print(random_lambda_vec)

    print("\nSaved files:")
    print(summary_path)
    print(bilevel_history_path)
    print(grid_history_path)
    print(random_history_path)


if __name__ == "__main__":
    run_experiment()