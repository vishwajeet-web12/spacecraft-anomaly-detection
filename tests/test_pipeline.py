"""
Smoke tests for the spacecraft anomaly detection pipeline.
Run with: python -m pytest tests/ -v
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.telemetry_generator import generate_telemetry, load_config
from models.lstm_autoencoder import NumPyLSTMAutoencoder


def test_config_loads():
    config = load_config("configs/config.yaml")
    assert config["data"]["n_samples"] == 50000
    assert config["model"]["lstm_units"] == 64


def test_telemetry_generation_shapes():
    config = load_config("configs/config.yaml")
    df, labels = generate_telemetry(config)
    assert len(df) == config["data"]["n_samples"]
    assert len(labels) > 0
    assert "label" in labels.columns
    assert labels["label"].isin([0, 1]).all()


def test_model_forward_and_error():
    model = NumPyLSTMAutoencoder(seq_length=10, n_features=3, lstm_units=8, seed=0)
    X = np.random.randn(4, 10, 3)
    errors = model.reconstruction_error(X)
    assert errors.shape == (4,)
    assert (errors >= 0).all()


def test_model_fit_runs():
    model = NumPyLSTMAutoencoder(seq_length=10, n_features=3, lstm_units=8, epochs=2, seed=0)
    X = np.random.randn(20, 10, 3)
    model.fit(X, epochs=2, batch_size=8, verbose=0)
    assert len(model.history["loss"]) == 2


if __name__ == "__main__":
    test_config_loads()
    test_telemetry_generation_shapes()
    test_model_forward_and_error()
    test_model_fit_runs()
    print("All smoke tests passed.")