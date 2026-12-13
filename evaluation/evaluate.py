"""
Compute precision, recall, F1 at the learned threshold and search for the
best threshold from the labeled test windows.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="Evaluate anomaly detection")
    parser.add_argument("--results", default="evaluation/anomalies.csv")
    parser.add_argument("--threshold", default="configs/threshold.json")
    args = parser.parse_args()

    df = pd.read_csv(args.results)
    y_true = df["true_label"].values
    errors = df["reconstruction_error"].values
    y_pred = df["predicted_label"].values
    stuck = df["stuck_sensor"].values.astype(bool)

    def metrics_at(thr):
        pred = ((errors > thr) | stuck).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return precision, recall, f1, tp, fp, fn

    with open(args.threshold, "r") as f:
        thr_info = json.load(f)
    current_thr = thr_info["threshold"]
    p, r, f1, tp, fp, fn = metrics_at(current_thr)

    print("=== Evaluation at learned threshold ===")
    print(f"Threshold: {current_thr:.6f}")
    print(f"Precision: {p:.4f}")
    print(f"Recall:    {r:.4f}")
    print(f"F1 score:  {f1:.4f}")
    print(f"TP={tp}  FP={fp}  FN={fn}")

    # Search best threshold
    candidate_thresholds = np.percentile(errors, np.linspace(50, 99.9, 50))
    best = None
    for c in candidate_thresholds:
        p2, r2, f2, _, _, _ = metrics_at(float(c))
        if best is None or f2 > best[0]:
            best = (f2, float(c), p2, r2)

    print("\n=== Best threshold search ===")
    print(f"Best F1:  {best[0]:.4f} at threshold {best[1]:.6f}")
    print(f"Precision: {best[2]:.4f}, Recall: {best[3]:.4f}")


if __name__ == "__main__":
    main()