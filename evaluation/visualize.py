"""
Plot reconstruction errors with anomaly flags and error distribution.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="Visualize anomaly detection results")
    parser.add_argument("--results", default="evaluation/anomalies.csv")
    parser.add_argument("--threshold", default="configs/threshold.json")
    parser.add_argument("--out-dir", default="evaluation/plots")
    args = parser.parse_args()

    df = pd.read_csv(args.results)
    with open(args.threshold, "r") as f:
        thr_info = json.load(f)
    threshold = thr_info["threshold"]

    os.makedirs(args.out_dir, exist_ok=True)

    errors = df["reconstruction_error"].values
    y_true = df["true_label"].values
    y_pred = df["predicted_label"].values

    # Plot 1: reconstruction error curve with threshold line
    plt.figure(figsize=(12, 4))
    plt.plot(errors, label="Reconstruction error", alpha=0.8)
    plt.axhline(threshold, color="red", linestyle="--", label=f"Threshold ({threshold:.4f})")
    anomaly_idx = np.where(y_pred == 1)[0]
    plt.scatter(anomaly_idx, errors[anomaly_idx], color="orange", s=15,
                label="Predicted anomaly", zorder=5)
    plt.yscale("log")
    plt.xlabel("Window index")
    plt.ylabel("Reconstruction error (MSE)")
    plt.title("Spacecraft Anomaly Detection — Reconstruction Errors")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "reconstruction_errors.png"), dpi=150)
    plt.close()

    # Plot 2: error distribution for normal vs anomalous
    normal_errors = errors[y_true == 0]
    anomalous_errors = errors[y_true == 1]
    plt.figure(figsize=(8, 5))
    bins = np.logspace(np.log10(errors.min()), np.log10(errors.max()), 41)
    plt.hist(normal_errors, bins=bins, alpha=0.6, label="Normal", color="steelblue", weights=np.full(len(normal_errors), 100 / max(len(normal_errors), 1)))
    plt.hist(anomalous_errors, bins=bins, alpha=0.6, label="Anomalous", color="darkorange", weights=np.full(len(anomalous_errors), 100 / max(len(anomalous_errors), 1)))
    plt.axvline(threshold, color="red", linestyle="--", label="Threshold")
    plt.xlabel("Reconstruction error (MSE)")
    plt.xscale("log")
    plt.ylabel("Share of group (%)")
    plt.title("Error Distribution: Normal vs Anomalous Windows")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "error_distribution.png"), dpi=150)
    plt.close()

    print(f"Saved plots to {args.out_dir}/")


if __name__ == "__main__":
    main()