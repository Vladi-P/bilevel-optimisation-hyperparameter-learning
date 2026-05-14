#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 11 23:15:00 2026

@author: vladipopova
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Loading multi-lambda summaries
kin_unrolled = pd.read_csv(
    RESULTS_DIR / "kin8nm_8lambda_unrolled_grid_random_summary.csv"
)

kin_implicit = pd.read_csv(
    RESULTS_DIR / "kin8nm_8lambda_implicit_grid_random_summary.csv"
)

sarcos_unrolled = pd.read_csv(
    RESULTS_DIR / "sarcos_21lambda_unrolled_grid_random_summary.csv"
)

# Helper function
def plot_lambda_heatmap(summary_df, method_name, title, filename):
    method_row = summary_df[summary_df["method"] == method_name]

    if method_row.empty:
        print(f"Method not found: {method_name}")
        print("Available methods:", summary_df["method"].tolist())
        return

    lambda_cols = [col for col in summary_df.columns if col.startswith("lambda_")]
    lambda_values = method_row[lambda_cols].values

    plt.figure(figsize=(12, 2))
    plt.imshow(lambda_values, aspect="auto")
    plt.colorbar(label="Lambda Value")

    plt.yticks([])
    plt.xticks(
        ticks=range(len(lambda_cols)),
        labels=lambda_cols,
        rotation=90
    )

    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=300)
    plt.show()


# kin8nm unrolled 8 lambdas
plot_lambda_heatmap(
    kin_unrolled,
    "unrolled_bilevel_8_lambda",
    "Feature-wise Lambdas: kin8nm Unrolled Bilevel",
    "heatmap_kin8nm_unrolled_8lambda.png"
)

# kin8nm implicit 8 lambdas
plot_lambda_heatmap(
    kin_implicit,
    "implicit_bilevel_8_lambda",
    "Feature-wise Lambdas: kin8nm Implicit Bilevel",
    "heatmap_kin8nm_implicit_8lambda.png"
)

# SARCOS unrolled 21 lambdas
plot_lambda_heatmap(
    sarcos_unrolled,
    "unrolled_bilevel_21_lambda",
    "Feature-wise Lambdas: SARCOS Unrolled Bilevel",
    "heatmap_sarcos_unrolled_21lambda.png"
)