"""
Synthetic spacecraft telemetry generator.

Produces realistic SMAP- / Curiosity rover-style multi-sensor telemetry with
normal behavior plus injected anomalies (drift, spike, dropout, noise burst).
Writes:
  - data/telemetry.csv        raw sensor readings with timestamps
  - data/anomaly_labels.csv   per-window anomaly ground truth (0/1 labels)
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml


@dataclass
class SensorSpec:
    name: str
    unit: str
    normal_mean: float
    normal_std: float


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def generate_normal_segment(
    n_steps: int,
    mean: float,
    std: float,
    daily_amplitude: float = 0.0,
    trend: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()

    t = np.arange(n_steps)
    noise = rng.normal(0.0, std, n_steps)
    daily = daily_amplitude * np.sin(2 * np.pi * t / 1440.0)
    slow_trend = trend * t

    return mean + noise + daily + slow_trend


def inject_anomaly(
    signal: np.ndarray,
    start: int,
    length: int,
    anomaly_type: str,
    severity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject a single anomaly into a copy of `signal` and return the full array."""
    sig = signal.copy()
    end = min(start + length, len(sig))

    if anomaly_type == "drift":
        ramp = np.linspace(0.0, severity * 5.0, end - start)
        sig[start:end] += ramp
    elif anomaly_type == "spike":
        sig[start:end] += severity * 3.0
    elif anomaly_type == "dropout":
        sig[start:end] = sig[start]
    elif anomaly_type == "noise_burst":
        sig[start:end] += rng.normal(0.0, severity * 2.0, end - start)
    else:
        raise ValueError(f"Unknown anomaly type: {anomaly_type}")

    return sig


def generate_telemetry(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_cfg = config["data"]
    win_cfg = config["window"]
    anomaly_cfg = config["anomaly"]

    rng = np.random.default_rng(data_cfg["random_seed"])

    n_samples = data_cfg["n_samples"]
    sensor_specs: List[SensorSpec] = [
        SensorSpec(**s) for s in data_cfg["sensors"]
    ]
    seq_length = win_cfg["seq_length"]
    stride = win_cfg["stride"]

    timestamps = np.arange(n_samples)
    frames: Dict[str, np.ndarray] = {}
    for spec in sensor_specs:
        daily_amp = rng.uniform(0.5 * spec.normal_std, 2.0 * spec.normal_std)
        frames[spec.name] = generate_normal_segment(
            n_samples,
            spec.normal_mean,
            spec.normal_std,
            daily_amplitude=daily_amp,
            rng=rng,
        )

    df = pd.DataFrame(frames)
    df.insert(0, "timestamp", timestamps)

    n_windows = (n_samples - seq_length) // stride + 1
    starts = np.arange(n_windows) * stride
    ends = starts + seq_length

    # Which readings are faulty, and what kind of fault each one is.
    reading_type = np.full(n_samples, "", dtype=object)
    faulty = np.zeros(n_samples, dtype=bool)
    window_labels = np.zeros(n_windows, dtype=int)

    # Add non-overlapping faults until the target share of windows touches one.
    target = int(n_windows * anomaly_cfg["anomaly_frac"])
    slots = rng.permutation(n_samples // seq_length) * seq_length

    for start in slots:
        if window_labels.sum() >= target:
            break
        end = start + seq_length
        anomaly_type = rng.choice(anomaly_cfg["anomaly_types"])
        severity = rng.uniform(1.5, 3.5)

        sensor_idx = rng.integers(0, len(sensor_specs))
        sensor_name = sensor_specs[sensor_idx].name

        modified = inject_anomaly(
            df[sensor_name].values,
            start,
            end - start,
            anomaly_type,
            severity,
            rng,
        )
        col_idx = df.columns.get_loc(sensor_name)
        df.iloc[start:end, col_idx] = modified[start:end]

        faulty[start:end] = True
        reading_type[start:end] = anomaly_type
        # A window is anomalous if it contains any faulty reading.
        window_labels[(starts < end) & (ends > start)] = 1

    anomaly_type_labels: List[str | None] = [None] * n_windows
    for w_idx in np.flatnonzero(window_labels):
        span = slice(starts[w_idx], ends[w_idx])
        kinds, counts = np.unique(
            reading_type[span][faulty[span]].astype(str), return_counts=True
        )
        anomaly_type_labels[w_idx] = str(kinds[counts.argmax()])

    label_records = []
    for w_idx in range(n_windows):
        start = w_idx * stride
        end = start + seq_length
        label_records.append(
            {
                "window_id": w_idx,
                "start_index": start,
                "end_index": end,
                "label": int(window_labels[w_idx]),
                "anomaly_type": anomaly_type_labels[w_idx] or "normal",
            }
        )
    labels_df = pd.DataFrame(label_records)

    return df, labels_df


def scale_sensors(
    df: pd.DataFrame, labels: pd.DataFrame, feature_cols: list, train_end: int
) -> np.ndarray:
    """Put every sensor on the same scale, learned from fault-free training readings."""
    fit_rows = np.arange(len(df)) < train_end
    for w in labels[labels["label"] == 1].itertuples():
        fit_rows[w.start_index : w.end_index] = False
    if not fit_rows.any():
        raise ValueError("No fault-free training readings to learn the scale from.")
    data = df[feature_cols].to_numpy(dtype=float)
    mean = data[fit_rows].mean(axis=0)
    std = data[fit_rows].std(axis=0)
    return (data - mean) / np.where(std > 0, std, 1.0)


def has_stuck_sensor(windows: np.ndarray, min_run: int = 5) -> np.ndarray:
    """Flag windows where any sensor repeats one exact value `min_run` times in a row.

    `windows` has shape (windows, readings, sensors).
    """
    same = np.diff(windows, axis=1) == 0
    if same.shape[1] < min_run - 1:
        return np.zeros(len(windows), dtype=bool)
    runs = np.lib.stride_tricks.sliding_window_view(same, min_run - 1, axis=1)
    return runs.all(axis=-1).any(axis=(1, 2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic spacecraft telemetry with anomalies."
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()

    config = load_config(args.config)
    os.makedirs(args.out_dir, exist_ok=True)

    telemetry_df, labels_df = generate_telemetry(config)

    telemetry_path = os.path.join(args.out_dir, "telemetry.csv")
    labels_path = os.path.join(args.out_dir, "anomaly_labels.csv")

    telemetry_df.to_csv(telemetry_path, index=False)
    labels_df.to_csv(labels_path, index=False)

    n_anomalies = int(labels_df["label"].sum())
    print(f"Generated {len(telemetry_df)} telemetry rows -> {telemetry_path}")
    print(f"Generated {len(labels_df)} windows -> {labels_path}")
    print(f"Anomalous windows: {n_anomalies} / {len(labels_df)} "
          f"({100.0 * n_anomalies / len(labels_df):.1f}%)")


if __name__ == "__main__":
    main()