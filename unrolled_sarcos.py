#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May  1 18:43:31 2026

@author: vladipopova
"""

"""
Unrolled bilevel optimisation for hyperparameter learning on SARCOS.

This script compares:
    1. Unrolled bilevel optimisation
    2. Grid search
    3. Random search

Dataset:
    SARCOS inverse dynamics robot-arm dataset.

Academic basis:
    - Unrolled bilevel optimisation:
        Maclaurin, Duvenaud and Adams (2015)
        Franceschi et al. (2018)

    - Grid/random search baselines:
        Hastie, Tibshirani and Friedman (2009)
        Bergstra and Bengio (2012)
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

    If use_subset=True, the training/validation split is taken from a smaller
    subset of the full training data. This is useful for debugging and for
    reducing runtime in unrolled differentiation.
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
    Closed-form ridge regression solution:

        w(lambda) = (X^T X + lambda I)^(-1) X^T y

    Used for grid search and random search.
    """

    n_features = X_train.shape[1]
    identity = torch.eye(n_features, dtype=torch.float32)

    A = X_train.T @ X_train + lambda_value * identity
    b = X_train.T @ y_train

    w = torch.linalg.solve(A, b)
    return w


def mse(X, y, w):
    predictions = X @ w
    return torch.mean((predictions - y) ** 2)



# 4. Black-box baseline methods


def grid_search(X_train, y_train, X_val, y_val, lambda_grid):
    """
    Grid search baseline.

    For each lambda:
        - train ridge regression using the closed-form solution
        - evaluate validation loss
        - choose lambda with the lowest validation loss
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
    This is useful because regularisation strengths usually vary
    over several orders of magnitude.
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



# 5. Unrolled bilevel optimisation


def lower_level_loss(X_train, y_train, w, log_lambda):
    """
    Lower-level objective:

        L_train(w, lambda) = MSE_train(w) + lambda ||w||^2

    lambda = exp(log_lambda), ensuring lambda > 0.
    """

    lambda_value = torch.exp(log_lambda)

    train_mse = mse(X_train, y_train, w)
    regularisation = lambda_value * torch.sum(w ** 2)

    return train_mse + regularisation


def validation_loss(X_val, y_val, w):
    """
    Upper-level objective:

        L_val(w_T(lambda))
    """

    return mse(X_val, y_val, w)


def unrolled_bilevel_optimisation(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    inner_steps=30,
    outer_steps=60,
    inner_lr=0.01,
    outer_lr=0.05
):
    """
    Unrolled bilevel optimisation.

    Inner loop:
        Gradient descent on the training objective.

    Outer loop:
        Updates lambda using validation loss after unrolled training.

    This differentiates through:
        w_0 -> w_1 -> ... -> w_T
    """

    n_features = X_train.shape[1]

    log_lambda = torch.tensor(0.0, requires_grad=True)
    outer_optimizer = torch.optim.Adam([log_lambda], lr=outer_lr)

    history = []
    start_time = time.time()

    for outer_iter in range(outer_steps):

        outer_optimizer.zero_grad()

        w = torch.zeros((n_features, 1), dtype=torch.float32, requires_grad=True)

        for _ in range(inner_steps):
            loss_inner = lower_level_loss(X_train, y_train, w, log_lambda)

            grad_w = torch.autograd.grad(
                loss_inner,
                w,
                create_graph=True
            )[0]

            w = w - inner_lr * grad_w

        loss_outer = validation_loss(X_val, y_val, w)

        loss_outer.backward()
        outer_optimizer.step()

        with torch.no_grad():
            current_lambda = torch.exp(log_lambda).item()
            current_val_loss = loss_outer.item()
            current_test_loss = mse(X_test, y_test, w).item()

        history.append({
            "outer_iteration": outer_iter,
            "lambda": current_lambda,
            "validation_loss": current_val_loss,
            "test_loss_during_unroll": current_test_loss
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

  
    # Unrolled bilevel method


    print("\nRunning unrolled bilevel optimisation...\n")

    log_lambda, unrolled_history, unrolled_runtime = unrolled_bilevel_optimisation(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        inner_steps=30,
        outer_steps=60,
        inner_lr=0.01,
        outer_lr=0.05
    )

    unrolled_lambda = torch.exp(log_lambda).item()

    unrolled_final_w = ridge_closed_form(X_train, y_train, unrolled_lambda)
    unrolled_final_val_loss = mse(X_val, y_val, unrolled_final_w).item()
    unrolled_final_test_loss = mse(X_test, y_test, unrolled_final_w).item()

   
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

    
    # Save results
  

    summary = pd.DataFrame([
        {
            "dataset": "SARCOS",
            "method": "unrolled_bilevel",
            "selected_lambda": unrolled_lambda,
            "validation_loss": unrolled_final_val_loss,
            "test_loss": unrolled_final_test_loss,
            "runtime_seconds": unrolled_runtime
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

    output_path = os.path.join(RESULTS_DIR, "unrolled_sarcos_summary.csv")
    summary.to_csv(output_path, index=False)

    unrolled_history_df = pd.DataFrame(unrolled_history)
    unrolled_history_path = os.path.join(RESULTS_DIR, "unrolled_sarcos_history.csv")
    unrolled_history_df.to_csv(unrolled_history_path, index=False)

    grid_history_df = pd.DataFrame(grid_history)
    grid_history_path = os.path.join(RESULTS_DIR, "grid_sarcos_history.csv")
    grid_history_df.to_csv(grid_history_path, index=False)

    random_history_df = pd.DataFrame(random_history)
    random_history_path = os.path.join(RESULTS_DIR, "random_sarcos_history.csv")
    random_history_df.to_csv(random_history_path, index=False)

    print("\nFinal summary:\n")
    print(summary)

    print(f"\nSaved summary to:\n{output_path}")
    print(f"Saved unrolled history to:\n{unrolled_history_path}")
    print(f"Saved grid history to:\n{grid_history_path}")
    print(f"Saved random history to:\n{random_history_path}")


if __name__ == "__main__":
    run_experiment()