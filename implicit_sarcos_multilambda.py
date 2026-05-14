#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May  1 20:28:56 2026

@author: vladipopova
"""

"""
Implicit bilevel optimisation with 21 feature-wise lambdas on SARCOS.

Compares:
    1. Implicit bilevel optimisation (21 lambdas)
    2. Random search (21 lambdas)
    3. Grid search (1 lambda)

Academic basis:
    - Pedregosa (2016) – implicit hypergradients
    - Bennett et al. (2008) – bilevel ML framework
    - Bergstra & Bengio (2012) – random search
"""

import os
import time
import numpy as np
import pandas as pd
import torch
import scipy.io

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



# PATHS


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)



# DATA LOADING


def load_sarcos(target_index=21, subset_size=8000):

    train_mat = scipy.io.loadmat(os.path.join(DATA_RAW_DIR, "sarcos_inv.mat"))
    test_mat = scipy.io.loadmat(os.path.join(DATA_RAW_DIR, "sarcos_inv_test.mat"))

    train_data = train_mat["sarcos_inv"]
    test_data = test_mat["sarcos_inv_test"]

    X = train_data[:, :21].astype(np.float32)
    y = train_data[:, target_index].astype(np.float32).reshape(-1, 1)

    X_test = test_data[:, :21].astype(np.float32)
    y_test = test_data[:, target_index].astype(np.float32).reshape(-1, 1)

    # Subsample for speed
    idx = np.random.choice(len(X), subset_size, replace=False)
    X, y = X[idx], y[idx]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    sx, sy = StandardScaler(), StandardScaler()

    X_train = sx.fit_transform(X_train)
    X_val = sx.transform(X_val)
    X_test = sx.transform(X_test)

    y_train = sy.fit_transform(y_train)
    y_val = sy.transform(y_val)
    y_test = sy.transform(y_test)

    return map(lambda x: torch.tensor(x, dtype=torch.float32),
               (X_train, y_train, X_val, y_val, X_test, y_test))


# CORE FUNCTIONS


def mse(X, y, w):
    return torch.mean((X @ w - y) ** 2)


def ridge_vector(X, y, lambda_vec):
    A = X.T @ X + torch.diag(lambda_vec)
    b = X.T @ y
    return torch.linalg.solve(A, b)


def ridge_scalar(X, y, lam):
    p = X.shape[1]
    return ridge_vector(X, y, torch.ones(p) * lam)


def differentiable_ridge(X, y, log_lambda):
    lam = torch.exp(log_lambda)
    A = X.T @ X + torch.diag(lam)
    b = X.T @ y
    return torch.linalg.solve(A, b)



# IMPLICIT BILEVEL


def implicit_bilevel(X_train, y_train, X_val, y_val, X_test, y_test):

    p = X_train.shape[1]
    log_lambda = torch.zeros(p, requires_grad=True)

    opt = torch.optim.Adam([log_lambda], lr=0.01)

    history = []
    start = time.time()

    for i in range(150):

        opt.zero_grad()

        w = differentiable_ridge(X_train, y_train, log_lambda)

        val_loss = mse(X_val, y_val, w)
        val_loss.backward()
        opt.step()

        with torch.no_grad():
            test_loss = mse(X_test, y_test, w).item()

        history.append({
            "iter": i,
            "val": val_loss.item(),
            "test": test_loss
        })

        if i % 10 == 0:
            print(f"Iter {i}: val={val_loss.item():.6f}, test={test_loss:.6f}")

    runtime = time.time() - start

    return torch.exp(log_lambda).detach(), history, runtime



# BASELINES


def grid_search(X_train, y_train, X_val, y_val):

    grid = np.logspace(-6, 2, 40)

    best_lam, best_loss = None, 1e9

    for lam in grid:
        w = ridge_scalar(X_train, y_train, lam)
        loss = mse(X_val, y_val, w).item()

        if loss < best_loss:
            best_loss, best_lam = loss, lam

    return best_lam


def random_search(X_train, y_train, X_val, y_val):

    best_vec, best_loss = None, 1e9

    for _ in range(150):

        lam = torch.tensor(10 ** np.random.uniform(-6, 2, 21), dtype=torch.float32)

        w = ridge_vector(X_train, y_train, lam)
        loss = mse(X_val, y_val, w).item()

        if loss < best_loss:
            best_loss, best_vec = loss, lam

    return best_vec



# MAIN


def run():

    print("\nLoading SARCOS...\n")

    X_train, y_train, X_val, y_val, X_test, y_test = load_sarcos()

    print("Running implicit bilevel (21 lambdas)...\n")

    lam_bilevel, hist, t_bilevel = implicit_bilevel(
        X_train, y_train, X_val, y_val, X_test, y_test
    )

    w_bilevel = ridge_vector(X_train, y_train, lam_bilevel)
    test_bilevel = mse(X_test, y_test, w_bilevel).item()

    print("\nRunning grid search...\n")

    lam_grid = grid_search(X_train, y_train, X_val, y_val)
    w_grid = ridge_scalar(X_train, y_train, lam_grid)
    test_grid = mse(X_test, y_test, w_grid).item()

    print("\nRunning random search...\n")

    lam_rand = random_search(X_train, y_train, X_val, y_val)
    w_rand = ridge_vector(X_train, y_train, lam_rand)
    test_rand = mse(X_test, y_test, w_rand).item()

    summary = pd.DataFrame([
        {"method": "implicit_bilevel", "test_loss": test_bilevel},
        {"method": "grid_search", "test_loss": test_grid},
        {"method": "random_search", "test_loss": test_rand}
    ])

    path = os.path.join(RESULTS_DIR, "sarcos_21lambda_implicit_summary.csv")
    summary.to_csv(path, index=False)

    print("\nFinal Results:\n")
    print(summary)
    print("\nSaved to:", path)


if __name__ == "__main__":
    run()