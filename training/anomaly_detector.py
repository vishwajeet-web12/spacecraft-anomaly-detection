"""
Score held-out telemetry and flag anomalies above the learned threshold.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.telemetry_generator import has_stuck_sensor, scale_sensors
from models.lstm_autoencoder import LSTMAutoencoder, ModelConfig


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def make_windows(df: pd.DataFrame, feature_cols: list, seq_length: int, stride: int):
    data = df[feature_cols].values
    n = len(data)
    n_windows = (n - seq_length) // stride + 1
    windows = np.zeros((n_windows, seq_length, len(feature_cols)))
    for i in range(n_windows):
        start = i * stride
        windows[i] = data[start:start + seq_length]
    return windows


def _weight_path(base_path: str = "models/weights.npz") -> str:
    """Return the weight file that actually exists on disk."""
    if os.path.exists(base_path):
        return base_path
    keras_path = base_path.rsplit(".", 1)[0] + ".weights.h5" if "." in base_path else base_path + ".weights.h5"
    if os.path.exists(keras_path):
        return keras_path
    return base_path


def main():
    parser = argparse.ArgumentParser(description="Detect anomalies in telemetry")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data", default="data/telemetry.csv")
    parser.add_argument("--labels", default="data/anomaly_labels.csv")
    parser.add_argument("--use-keras", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config["data"]
    win_cfg = config["window"]

    feature_cols = [s["name"] for s in data_cfg["sensors"]]

    df = pd.read_csv(args.data)
    labels_df = pd.read_csv(args.labels)

    n = len(df)
    train_end = int(n * data_cfg["train_frac"])
    scaled = df.copy()
    scaled[feature_cols] = scale_sensors(df, labels_df, feature_cols, train_end)
    # Start on the first whole window inside the test period, to match the labels.
    test_start_window = -(-train_end // win_cfg["stride"])
    test_df = scaled.iloc[test_start_window * win_cfg["stride"]:]

    X_test = make_windows(test_df, feature_cols,
                          win_cfg["seq_length"], win_cfg["stride"])
    print(f"Test windows: {X_test.shape}")

    mc = ModelConfig.load("models/config.json")
    model = LSTMAutoencoder(use_keras=args.use_keras, **mc.__dict__)

    weight_path = _weight_path("models/weights.npz")
    model.load_weights(weight_path)
    print(f"Loaded model weights from {weight_path}")

    with open("configs/threshold.json", "r") as f:
        thr = json.load(f)
    threshold = thr["threshold"]
    print(f"Using threshold: {threshold:.6f}")

    errors = model.reconstruction_error(X_test)
    stuck = has_stuck_sensor(X_test)
    predictions = ((errors > threshold) | stuck).astype(int)

    n_test_windows = len(predictions)
    label_subset = labels_df.iloc[test_start_window:test_start_window + n_test_windows].reset_index(drop=True)

    results = pd.DataFrame({
        "window_id": label_subset["window_id"],
        "start_index": label_subset["start_index"],
        "end_index": label_subset["end_index"],
        "true_label": label_subset["label"],
        "anomaly_type": label_subset["anomaly_type"],
        "reconstruction_error": errors,
        "stuck_sensor": stuck,
        "predicted_label": predictions,
    })

    os.makedirs("evaluation", exist_ok=True)
    out_path = "evaluation/anomalies.csv"
    results.to_csv(out_path, index=False)
    print(f"Wrote detection results -> {out_path}")

    n_flagged = int(predictions.sum())
    n_true = int(label_subset["label"].sum())
    print(f"Flagged {n_flagged} / {n_test_windows} windows as anomalies "
          f"({100.0 * n_flagged / n_test_windows:.1f}%)")
    print(f"True anomalies in test set: {n_true}")


if __name__ == "__main__":
    main()