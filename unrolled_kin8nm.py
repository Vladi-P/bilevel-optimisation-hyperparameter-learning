#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May  1 18:19:20 2026

@author: vladipopova
"""

"""
Unrolled bilevel optimisation for hyperparameter learning on kin8nm.

This script compares:
    1. Unrolled bilevel optimisation
    2. Grid search
    3. Random search

Dataset:
    kin8nm robot-arm kinematics regression dataset from OpenML.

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

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



# 1. Project paths


# This assumes the script is saved inside:
# Bilevel_Optimisation_Hyperparameter_Learning/scripts/

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)



# 2. Data loading and preprocessing


def load_kin8nm(random_state=42):
    """
    Loads kin8nm from OpenML.

    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test as PyTorch tensors.

    Data split:
        - 60% training
        - 20% validation
        - 20% testing

    Training data:
        Used for the lower-level optimisation problem.

    Validation data:
        Used for the upper-level hyperparameter optimisation problem.

    Test data:
        Used only at the end to evaluate final performance.
    """

    data = fetch_openml(data_id=189, as_frame=False)

    X = data.data.astype(np.float32)
    y = data.target.astype(np.float32).reshape(-1, 1)

    # First split: 80% train+validation, 20% test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state
    )

    # Second split: from the 80%, make 60% train and 20% validation overall
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=random_state
    )

    # Standardise features and target using training statistics only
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

    This is used for grid search and random search.
    """

    n_features = X_train.shape[1]
    identity = torch.eye(n_features, dtype=torch.float32)

    A = X_train.T @ X_train + lambda_value * identity
    b = X_train.T @ y_train

    w = torch.linalg.solve(A, b)
    return w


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

    For each lambda:
        - train model using closed-form ridge regression
        - evaluate validation loss
        - keep the lambda with the lowest validation loss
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

    This is appropriate because regularisation strengths often vary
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

    lambda is represented as exp(log_lambda), ensuring lambda > 0.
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
    inner_steps=50,
    outer_steps=100,
    inner_lr=0.01,
    outer_lr=0.05
):
    """
    Unrolled bilevel optimisation.

    Inner loop:
        Runs gradient descent on the training objective.

    Outer loop:
        Updates lambda using the validation loss after the unrolled
        training procedure.

    This follows the unrolled differentiation idea:
        w_0 -> w_1 -> ... -> w_T
    and differentiates validation loss through the optimisation path.
    """

    n_features = X_train.shape[1]

    # Optimise log(lambda), not lambda directly.
    log_lambda = torch.tensor(0.0, requires_grad=True)

    outer_optimizer = torch.optim.Adam([log_lambda], lr=outer_lr)

    history = []
    start_time = time.time()

    for outer_iter in range(outer_steps):

        outer_optimizer.zero_grad()

        # Start lower-level training from zero weights each outer iteration
        w = torch.zeros((n_features, 1), dtype=torch.float32, requires_grad=True)

        # Unroll lower-level gradient descent
        for _ in range(inner_steps):
            loss_inner = lower_level_loss(X_train, y_train, w, log_lambda)

            grad_w = torch.autograd.grad(
                loss_inner,
                w,
                create_graph=True
            )[0]

            w = w - inner_lr * grad_w

        # Upper-level validation loss
        loss_outer = validation_loss(X_val, y_val, w)

        # Differentiate validation loss through all inner updates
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

    print("\nLoading kin8nm dataset...\n")

    X_train, y_train, X_val, y_val, X_test, y_test = load_kin8nm()

    print("Dataset loaded.")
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
        inner_steps=50,
        outer_steps=100,
        inner_lr=0.01,
        outer_lr=0.05
    )

    unrolled_lambda = torch.exp(log_lambda).item()

    # Refit final ridge model with selected lambda using closed-form solution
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

   
    # Saving results


    summary = pd.DataFrame([
        {
            "dataset": "kin8nm",
            "method": "unrolled_bilevel",
            "selected_lambda": unrolled_lambda,
            "validation_loss": unrolled_final_val_loss,
            "test_loss": unrolled_final_test_loss,
            "runtime_seconds": unrolled_runtime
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

    output_path = os.path.join(RESULTS_DIR, "unrolled_kin8nm_summary.csv")
    summary.to_csv(output_path, index=False)

    unrolled_history_df = pd.DataFrame(unrolled_history)
    unrolled_history_path = os.path.join(RESULTS_DIR, "unrolled_kin8nm_history.csv")
    unrolled_history_df.to_csv(unrolled_history_path, index=False)

    print("\nFinal summary:\n")
    print(summary)

    print(f"\nSaved summary to:\n{output_path}")
    print(f"\nSaved unrolled optimisation history to:\n{unrolled_history_path}")


if __name__ == "__main__":
    run_experiment()