"""
Train the LSTM autoencoder on normal spacecraft telemetry only.
Saves model weights and the anomaly threshold.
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
from data.telemetry_generator import scale_sensors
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


def main():
    parser = argparse.ArgumentParser(description="Train LSTM anomaly detector")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data", default="data/telemetry.csv")
    parser.add_argument("--labels", default="data/anomaly_labels.csv")
    parser.add_argument("--use-keras", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config["data"]
    win_cfg = config["window"]
    model_cfg = config["model"]

    feature_cols = [s["name"] for s in data_cfg["sensors"]]

    df = pd.read_csv(args.data)
    labels_df = pd.read_csv(args.labels)

    train_end = int(len(df) * data_cfg["train_frac"])
    scaled = df.copy()
    scaled[feature_cols] = scale_sensors(df, labels_df, feature_cols, train_end)

    # Only the training period: the later test period stays unseen.
    X_all = make_windows(scaled.iloc[:train_end], feature_cols, win_cfg["seq_length"], win_cfg["stride"])
    n_windows = len(X_all)
    print(f"Total windows: {n_windows}")

    label_map = labels_df.set_index("window_id")["label"].to_dict()
    normal_idxs = [i for i in range(n_windows) if label_map.get(i, 0) == 0]
    X_train = X_all[normal_idxs]

    print(f"Normal training windows: {X_train.shape[0]} "
          f"(excluded {n_windows - X_train.shape[0]} anomalous windows)")

    mc = ModelConfig(
        seq_length=win_cfg["seq_length"],
        n_features=len(feature_cols),
        latent_dim=model_cfg["latent_dim"],
        lstm_units=model_cfg["lstm_units"],
        dropout=model_cfg["dropout"],
        learning_rate=model_cfg["learning_rate"],
        epochs=model_cfg["epochs"],
        batch_size=model_cfg["batch_size"],
    )

    keras_kwargs = {
        k: v for k, v in mc.__dict__.items()
        if k not in ("epochs", "batch_size")
    }

    model = LSTMAutoencoder(use_keras=args.use_keras, **keras_kwargs)

    fit_kwargs = dict(epochs=mc.epochs, batch_size=mc.batch_size, verbose=1)
    if not args.use_keras:
        fit_kwargs["learning_rate"] = mc.learning_rate

    model.fit(X_train, **fit_kwargs)

    os.makedirs("models", exist_ok=True)
    mc.save("models/config.json")
    model.save_weights("models/weights.npz")
    print("Saved model config -> models/config.json")
    print("Saved model weights -> models/weights.npz")

    train_errors = model.reconstruction_error(X_train)
    threshold = np.percentile(train_errors, config["anomaly"]["threshold_percentile"])

    os.makedirs("configs", exist_ok=True)
    with open("configs/threshold.json", "w") as f:
        json.dump({"threshold": float(threshold),
                   "percentile": config["anomaly"]["threshold_percentile"]}, f, indent=2)
    print(f"Anomaly threshold (p{config['anomaly']['threshold_percentile']}): {threshold:.6f}")
    print("Saved threshold -> configs/threshold.json")


if __name__ == "__main__":
    main()