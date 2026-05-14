#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May  1 18:59:22 2026

@author: vladipopova
"""

"""
Implicit differentiation for bilevel hyperparameter learning on SARCOS.

This script compares:
    1. Implicit bilevel optimisation
    2. Grid search
    3. Random search

Dataset:
    SARCOS inverse dynamics robot-arm dataset.

Academic basis:
    - Implicit / approximate-gradient hyperparameter optimisation:
        Pedregosa (2016), "Hyperparameter Optimization with Approximate Gradient"

    - Grid/random search baselines:
        Hastie, Tibshirani and Friedman (2009)
        Bergstra and Bengio (2012)

Method:
    The lower-level ridge regression problem is solved in closed form:
        w*(lambda) = (X^T X + lambda I)^(-1) X^T y

    The validation loss is then differentiated through this solution with
    respect to lambda. This corresponds to implicit differentiation through
    the lower-level optimality system.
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
        First 21 columns.

    Target:
        target_index column.
        target_index=21 corresponds to the first torque output.

    If use_subset=True, only a subset of the training data is used.
    This keeps the experiment computationally manageable.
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
    Closed-form ridge regression solution used for grid and random search:

        w(lambda) = (X^T X + lambda I)^(-1) X^T y

    This is non-optimised with respect to lambda in the black-box baselines.
    """

    n_features = X_train.shape[1]
    identity = torch.eye(n_features, dtype=torch.float32)

    A = X_train.T @ X_train + lambda_value * identity
    b = X_train.T @ y_train

    w = torch.linalg.solve(A, b)
    return w


def differentiable_ridge_solution(X_train, y_train, log_lambda):
    """
    Differentiable lower-level ridge regression solution.

    lambda = exp(log_lambda), ensuring lambda > 0.

    PyTorch differentiates through torch.linalg.solve, allowing the
    validation loss to be differentiated with respect to log_lambda.
    """

    lambda_value = torch.exp(log_lambda)

    n_features = X_train.shape[1]
    identity = torch.eye(n_features, dtype=torch.float32)

    A = X_train.T @ X_train + lambda_value * identity
    b = X_train.T @ y_train

    w_star = torch.linalg.solve(A, b)

    return w_star


def mse(X, y, w):
    predictions = X @ w
    return torch.mean((predictions - y) ** 2)



# 4. Black-box baselines


def grid_search(X_train, y_train, X_val, y_val, lambda_grid):
    """
    Grid search baseline.

    For each candidate lambda:
        - solve ridge regression
        - compute validation loss
        - select lambda with lowest validation loss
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

    Lambdas are sampled log-uniformly from 10^low to 10^high.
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
    outer_lr=0.01
):
    """
    Implicit bilevel optimisation for ridge regression.

    Lower level:
        w*(lambda) = argmin_w MSE_train(w) + lambda ||w||^2

    Upper level:
        min_lambda MSE_val(w*(lambda))

    In this ridge setting, the lower-level optimality condition is:
        (X^T X + lambda I)w = X^T y

    Differentiating validation loss through this solution corresponds
    to implicit differentiation.
    """

    log_lambda = torch.tensor(0.0, requires_grad=True)
    optimiser = torch.optim.Adam([log_lambda], lr=outer_lr)

    history = []
    start_time = time.time()

    for outer_iter in range(outer_steps):

        optimiser.zero_grad()

        w_star = differentiable_ridge_solution(X_train, y_train, log_lambda)

        val_loss = mse(X_val, y_val, w_star)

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

    print("\nLoading SARCOS dataset...\n")

    X_train, y_train, X_val, y_val, X_test, y_test = load_sarcos(
        random_state=42,
        target_index=21,
        use_subset=True,
        subset_size=8000
    )

    print("\nDataset loaded.")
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
        outer_lr=0.01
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
            "dataset": "SARCOS",
            "method": "implicit_bilevel",
            "selected_lambda": implicit_lambda,
            "validation_loss": implicit_final_val_loss,
            "test_loss": implicit_final_test_loss,
            "runtime_seconds": implicit_runtime
        },
        {
            "dataset": "SARCOS",
            "method": "grid_search",
            "selected_lambda": grid_lambda,
            "validation_loss": grid_val_loss,
            "test_loss": grid_test_loss,
            "runtime_seconds": None
        },
        {
            "dataset": "SARCOS",
            "method": "random_search",
            "selected_lambda": random_lambda,
            "validation_loss": random_val_loss,
            "test_loss": random_test_loss,
            "runtime_seconds": None
        }
    ])

    output_path = os.path.join(RESULTS_DIR, "implicit_sarcos_summary.csv")
    summary.to_csv(output_path, index=False)

    implicit_history_df = pd.DataFrame(implicit_history)
    implicit_history_path = os.path.join(RESULTS_DIR, "implicit_sarcos_history.csv")
    implicit_history_df.to_csv(implicit_history_path, index=False)

    grid_history_df = pd.DataFrame(grid_history)
    grid_history_path = os.path.join(RESULTS_DIR, "grid_sarcos_history_from_implicit.csv")
    grid_history_df.to_csv(grid_history_path, index=False)

    random_history_df = pd.DataFrame(random_history)
    random_history_path = os.path.join(RESULTS_DIR, "random_sarcos_history_from_implicit.csv")
    random_history_df.to_csv(random_history_path, index=False)

    print("\nFinal summary:\n")
    print(summary)

    print(f"\nSaved summary to:\n{output_path}")
    print(f"Saved implicit history to:\n{implicit_history_path}")
    print(f"Saved grid history to:\n{grid_history_path}")
    print(f"Saved random history to:\n{random_history_path}")


if __name__ == "__main__":
    run_experiment()