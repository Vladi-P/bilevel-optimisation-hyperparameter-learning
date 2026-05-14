#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May  1 19:50:11 2026

@author: vladipopova
"""

"""
Non-convex bilevel hyperparameter learning on kin8nm.

This script compares:
    1. Unrolled bilevel optimisation for weight decay
    2. Grid search
    3. Random search

Dataset:
    kin8nm robot-arm kinematics dataset from OpenML.

Why this is non-convex:
    Ridge regression is convex because the model is linear.
    Here, the model is a neural network with a hidden layer, so the training
    objective is non-convex in the network parameters.

Academic basis:
    - Unrolled bilevel optimisation:
        Maclaurin, Duvenaud and Adams (2015)
        Franceschi et al. (2018)

    - Random search:
        Bergstra and Bengio (2012)

    - Grid search:
        Standard classical baseline, e.g. Hastie, Tibshirani and Friedman (2009)
"""

import os
import time
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



# 1. Project paths


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)



# 2. Data loading


def load_kin8nm(random_state=42):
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



# 3. Neural network model


class SmallMLP(nn.Module):
    """
    Small one-hidden-layer neural network.

    This makes the lower-level training problem non-convex.
    """

    def __init__(self, input_dim, hidden_dim=20):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        return self.fc2(x)


def mse_loss(model, X, y):
    return F.mse_loss(model(X), y)


def l2_penalty(model):
    penalty = torch.tensor(0.0)
    for param in model.parameters():
        penalty = penalty + torch.sum(param ** 2)
    return penalty



# 4. Standard neural network training for grid/random search


def train_standard_model(
    X_train,
    y_train,
    X_val,
    y_val,
    lambda_value,
    hidden_dim=20,
    train_steps=300,
    learning_rate=0.01,
    seed=42
):
    """
    Trains a neural network for a fixed lambda.

    This is used by grid search and random search.
    """

    torch.manual_seed(seed)

    input_dim = X_train.shape[1]
    model = SmallMLP(input_dim=input_dim, hidden_dim=hidden_dim)

    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for _ in range(train_steps):
        optimiser.zero_grad()

        train_loss = mse_loss(model, X_train, y_train)
        reg_loss = lambda_value * l2_penalty(model)

        loss = train_loss + reg_loss
        loss.backward()

        optimiser.step()

    with torch.no_grad():
        val_loss = mse_loss(model, X_val, y_val).item()

    return model, val_loss



# 5. Grid search baseline


def grid_search(
    X_train,
    y_train,
    X_val,
    y_val,
    lambda_grid,
    hidden_dim=20,
    train_steps=300,
    learning_rate=0.01
):
    best_lambda = None
    best_val_loss = float("inf")
    best_model = None
    results = []

    start_time = time.time()

    for i, lambda_value in enumerate(lambda_grid):
        print(f"Grid search {i+1}/{len(lambda_grid)}: lambda={lambda_value:.6g}")

        model, val_loss = train_standard_model(
            X_train,
            y_train,
            X_val,
            y_val,
            lambda_value=float(lambda_value),
            hidden_dim=hidden_dim,
            train_steps=train_steps,
            learning_rate=learning_rate,
            seed=42
        )

        results.append({
            "lambda": float(lambda_value),
            "validation_loss": val_loss
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_lambda = float(lambda_value)
            best_model = copy.deepcopy(model)

    runtime = time.time() - start_time

    return best_lambda, best_val_loss, best_model, results, runtime



# 6. Random search baseline


def random_search(
    X_train,
    y_train,
    X_val,
    y_val,
    n_samples=20,
    low=-6,
    high=0,
    hidden_dim=20,
    train_steps=300,
    learning_rate=0.01,
    random_state=42
):
    rng = np.random.default_rng(random_state)
    sampled_lambdas = 10 ** rng.uniform(low, high, size=n_samples)

    best_lambda = None
    best_val_loss = float("inf")
    best_model = None
    results = []

    start_time = time.time()

    for i, lambda_value in enumerate(sampled_lambdas):
        print(f"Random search {i+1}/{n_samples}: lambda={lambda_value:.6g}")

        model, val_loss = train_standard_model(
            X_train,
            y_train,
            X_val,
            y_val,
            lambda_value=float(lambda_value),
            hidden_dim=hidden_dim,
            train_steps=train_steps,
            learning_rate=learning_rate,
            seed=42
        )

        results.append({
            "lambda": float(lambda_value),
            "validation_loss": val_loss
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_lambda = float(lambda_value)
            best_model = copy.deepcopy(model)

    runtime = time.time() - start_time

    return best_lambda, best_val_loss, best_model, results, runtime



# 7. Functional neural network for unrolled bilevel optimisation


def initialise_parameters(input_dim, hidden_dim=20, seed=42):
    """
    Creates neural network parameters manually.

    We do this manually so that the inner-loop updates remain differentiable.
    """

    torch.manual_seed(seed)

    W1 = torch.randn(input_dim, hidden_dim) * 0.1
    b1 = torch.zeros(hidden_dim)
    W2 = torch.randn(hidden_dim, 1) * 0.1
    b2 = torch.zeros(1)

    params = [
        W1.requires_grad_(),
        b1.requires_grad_(),
        W2.requires_grad_(),
        b2.requires_grad_()
    ]

    return params


def functional_forward(X, params):
    W1, b1, W2, b2 = params
    hidden = torch.tanh(X @ W1 + b1)
    output = hidden @ W2 + b2
    return output


def functional_l2_penalty(params):
    penalty = torch.tensor(0.0)
    for param in params:
        penalty = penalty + torch.sum(param ** 2)
    return penalty


def functional_mse(X, y, params):
    predictions = functional_forward(X, params)
    return F.mse_loss(predictions, y)


def unrolled_bilevel_optimisation(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    hidden_dim=20,
    inner_steps=50,
    outer_steps=80,
    inner_lr=0.01,
    outer_lr=0.05
):
    """
    Unrolled bilevel optimisation.

    Lower-level problem:
        train neural network parameters for fixed lambda

    Upper-level problem:
        update lambda to minimise validation loss after inner training

    Since the neural network is non-convex, this tests bilevel optimisation
    in a more difficult setting than ridge regression.
    """

    input_dim = X_train.shape[1]

    log_lambda = torch.tensor(-4.0, requires_grad=True)
    outer_optimiser = torch.optim.Adam([log_lambda], lr=outer_lr)

    history = []
    start_time = time.time()

    for outer_iter in range(outer_steps):

        outer_optimiser.zero_grad()

        params = initialise_parameters(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            seed=42
        )

        for _ in range(inner_steps):
            lambda_value = torch.exp(log_lambda)

            train_mse = functional_mse(X_train, y_train, params)
            reg_loss = lambda_value * functional_l2_penalty(params)
            inner_loss = train_mse + reg_loss

            grads = torch.autograd.grad(
                inner_loss,
                params,
                create_graph=True
            )

            params = [
                param - inner_lr * grad
                for param, grad in zip(params, grads)
            ]

        val_loss = functional_mse(X_val, y_val, params)

        val_loss.backward()
        outer_optimiser.step()

        with torch.no_grad():
            current_lambda = torch.exp(log_lambda).item()
            current_val_loss = val_loss.item()
            current_test_loss = functional_mse(X_test, y_test, params).item()

        history.append({
            "outer_iteration": outer_iter,
            "lambda": current_lambda,
            "validation_loss": current_val_loss,
            "test_loss_during_unroll": current_test_loss
        })

        if outer_iter % 10 == 0:
            print(
                f"Outer iter {outer_iter:03d} | "
                f"lambda={current_lambda:.6g} | "
                f"val={current_val_loss:.6f} | "
                f"test={current_test_loss:.6f}"
            )

    runtime = time.time() - start_time

    return log_lambda.detach(), history, runtime



# 8. Main experiment


def run_experiment():

    print("\nLoading kin8nm dataset...\n")

    X_train, y_train, X_val, y_val, X_test, y_test = load_kin8nm()

    print("Dataset loaded.")
    print(f"Training samples:   {X_train.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")
    print(f"Test samples:       {X_test.shape[0]}")
    print(f"Number of features: {X_train.shape[1]}")

    hidden_dim = 20

    
    # Bilevel method
 

    print("\nRunning non-convex unrolled bilevel optimisation...\n")

    log_lambda, bilevel_history, bilevel_runtime = unrolled_bilevel_optimisation(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        hidden_dim=hidden_dim,
        inner_steps=50,
        outer_steps=80,
        inner_lr=0.01,
        outer_lr=0.05
    )

    bilevel_lambda = torch.exp(log_lambda).item()

    # Train final model using selected lambda
    bilevel_model, bilevel_val_loss = train_standard_model(
        X_train,
        y_train,
        X_val,
        y_val,
        lambda_value=bilevel_lambda,
        hidden_dim=hidden_dim,
        train_steps=300,
        learning_rate=0.01,
        seed=42
    )

    with torch.no_grad():
        bilevel_test_loss = mse_loss(bilevel_model, X_test, y_test).item()

    
    # Grid search
   

    print("\nRunning grid search...\n")

    lambda_grid = np.logspace(-6, 0, 20)

    grid_lambda, grid_val_loss, grid_model, grid_history, grid_runtime = grid_search(
        X_train,
        y_train,
        X_val,
        y_val,
        lambda_grid=lambda_grid,
        hidden_dim=hidden_dim,
        train_steps=300,
        learning_rate=0.01
    )

    with torch.no_grad():
        grid_test_loss = mse_loss(grid_model, X_test, y_test).item()

    
    # Random search


    print("\nRunning random search...\n")

    random_lambda, random_val_loss, random_model, random_history, random_runtime = random_search(
        X_train,
        y_train,
        X_val,
        y_val,
        n_samples=20,
        low=-6,
        high=0,
        hidden_dim=hidden_dim,
        train_steps=300,
        learning_rate=0.01,
        random_state=42
    )

    with torch.no_grad():
        random_test_loss = mse_loss(random_model, X_test, y_test).item()

    
    # Save results


    summary = pd.DataFrame([
        {
            "dataset": "kin8nm",
            "model": "small_neural_network",
            "method": "unrolled_bilevel",
            "selected_lambda": bilevel_lambda,
            "validation_loss": bilevel_val_loss,
            "test_loss": bilevel_test_loss,
            "runtime_seconds": bilevel_runtime
        },
        {
            "dataset": "kin8nm",
            "model": "small_neural_network",
            "method": "grid_search",
            "selected_lambda": grid_lambda,
            "validation_loss": grid_val_loss,
            "test_loss": grid_test_loss,
            "runtime_seconds": grid_runtime
        },
        {
            "dataset": "kin8nm",
            "model": "small_neural_network",
            "method": "random_search",
            "selected_lambda": random_lambda,
            "validation_loss": random_val_loss,
            "test_loss": random_test_loss,
            "runtime_seconds": random_runtime
        }
    ])

    summary_path = os.path.join(RESULTS_DIR, "nonconvex_kin8nm_summary.csv")
    summary.to_csv(summary_path, index=False)

    pd.DataFrame(bilevel_history).to_csv(
        os.path.join(RESULTS_DIR, "nonconvex_kin8nm_bilevel_history.csv"),
        index=False
    )

    pd.DataFrame(grid_history).to_csv(
        os.path.join(RESULTS_DIR, "nonconvex_kin8nm_grid_history.csv"),
        index=False
    )

    pd.DataFrame(random_history).to_csv(
        os.path.join(RESULTS_DIR, "nonconvex_kin8nm_random_history.csv"),
        index=False
    )

    print("\nFinal summary:\n")
    print(summary)

    print(f"\nSaved summary to:\n{summary_path}")


if __name__ == "__main__":
    run_experiment()