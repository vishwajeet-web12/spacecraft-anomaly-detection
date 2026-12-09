"""
Spacecraft Anomaly Detection — Streamlit application.

Professional interface for training an LSTM autoencoder on spacecraft telemetry
and detecting anomalies in held-out sensor windows.

Run locally:
    python -m streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.telemetry_generator import generate_telemetry, load_config
from models.lstm_autoencoder import LSTMAutoencoder, ModelConfig


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Spacecraft Anomaly Detection",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom styling — mission control aesthetic, no marketing fluff
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --bg-dark: #0b0e11;
        --bg-panel: #111519;
        --bg-surface: #181d23;
        --border: #2a3036;
        --text: #e8eaed;
        --text-muted: #8b949e;
        --accent: #3b82f6;
        --accent-hover: #2563eb;
        --danger: #ef4444;
        --warning: #f59e0b;
        --success: #10b981;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
        background: var(--bg-dark);
    }

    .main-header {
        background: linear-gradient(135deg, #0b0e11 0%, #111519 100%);
        border-bottom: 1px solid var(--border);
        padding: 1.5rem 0;
        margin-bottom: 2rem;
    }

    .main-header h1 {
        color: var(--text);
        font-size: 1.75rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }

    .main-header p {
        color: var(--text-muted);
        font-size: 0.875rem;
        margin: 0.25rem 0 0 0;
    }

    .page-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: var(--text);
        margin-bottom: 0.5rem;
    }

    .page-subtitle {
        color: var(--text-muted);
        font-size: 0.875rem;
        margin-bottom: 1.5rem;
    }

    .panel {
        background: var(--bg-panel);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1.25rem;
        margin-bottom: 1.5rem;
    }

    .panel h3 {
        color: var(--text);
        font-size: 0.875rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin: 0 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid var(--border);
    }

    .metric-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 1rem;
        margin: 1rem 0;
    }

    .metric-card {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1rem;
    }

    .metric-card .label {
        font-size: 0.75rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }

    .metric-card .value {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--text);
        font-variant-numeric: tabular-nums;
    }

    .metric-card .delta {
        font-size: 0.75rem;
        margin-top: 0.25rem;
    }

    .stAlert > div {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        color: var(--text);
    }

    .stButton > button {
        background: var(--accent);
        border: none;
        color: white;
        font-weight: 600;
        border-radius: 6px;
        padding: 0.6rem 1.25rem;
        font-size: 0.875rem;
    }

    .stButton > button:hover {
        background: var(--accent-hover);
    }

    .stButton > button[kind="secondary"] {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        color: var(--text);
    }

    .stButton > button[kind="secondary"]:hover {
        background: var(--bg-surface);
        border-color: var(--accent);
    }

    .stDataFrame {
        background: var(--bg-panel);
        border: 1px solid var(--border);
    }

    .confusion-header {
        font-size: 0.75rem;
        font-weight: 600;
        color: var(--text-muted);
        text-align: center;
        padding: 0.5rem 0;
    }

    .confusion-cell {
        font-size: 1.25rem;
        font-weight: 700;
        color: var(--text);
        text-align: center;
        padding: 0.75rem 0;
    }

    .confusion-cell.tp { color: var(--success); }
    .confusion-cell.fp { color: var(--warning); }
    .confusion-cell.fn { color: var(--danger); }
    .confusion-cell.tn { color: var(--accent); }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        color: var(--text-muted);
        border-radius: 6px;
        padding: 0.5rem 1rem;
    }

    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: var(--accent);
        color: white;
    }

    .footer {
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid var(--border);
        color: var(--text-muted);
        font-size: 0.75rem;
        text-align: center;
    }

    .status-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }

    .status-chip.ok {
        background: rgba(16, 185, 129, 0.1);
        color: var(--success);
        border: 1px solid rgba(16, 185, 129, 0.2);
    }

    .status-chip.warn {
        background: rgba(245, 158, 11, 0.1);
        color: var(--warning);
        border: 1px solid rgba(245, 158, 11, 0.2);
    }

    .status-chip.err {
        background: rgba(239, 68, 68, 0.1);
        color: var(--danger);
        border: 1px solid rgba(239, 68, 68, 0.2);
    }

    .dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
    }

    .dot.ok { background: var(--success); }
    .dot.warn { background: var(--warning); }
    .dot.err { background: var(--danger); }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
st.markdown(
    """
    <div class="main-header">
        <div style="display: flex; align-items: center; gap: 0.75rem;">
            <div>
                <h1>Spacecraft Anomaly Detection</h1>
                <p>LSTM autoencoder for unsupervised anomaly detection on spacecraft telemetry</p>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
for key, default in {
    "telemetry_df": None,
    "labels_df": None,
    "model": None,
    "model_config": None,
    "threshold": None,
    "results_df": None,
    "threshold_pct": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

CONFIG_PATH = "configs/config.yaml"

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Navigation")
    page = st.radio(
        "Section",
        ["1. Data Generation", "2. Model Training", "3. Anomaly Detection", "4. Evaluation"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("### Configuration")
    st.code(CONFIG_PATH, language=None)

# ---------------------------------------------------------------------------
# Page 1: Data Generation
# ---------------------------------------------------------------------------
if page == "1. Data Generation":
    st.markdown('<div class="page-title">1. Data Generation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Generate synthetic spacecraft telemetry with injected anomalies '
        '(sensor drift, spikes, dropouts, noise bursts). Creates data/telemetry.csv and data/anomaly_labels.csv.</div>',
        unsafe_allow_html=True,
    )

    config = load_config(CONFIG_PATH)

    col1, col2, col3 = st.columns(3)
    with col1:
        n_samples = st.number_input(
            "Total timesteps",
            min_value=1000,
            max_value=200000,
            value=int(config["data"]["n_samples"]),
            step=1000,
        )
        anomaly_frac = st.slider(
            "Anomaly fraction",
            min_value=0.0,
            max_value=0.5,
            value=float(config["anomaly"]["anomaly_frac"]),
            step=0.01,
        )
    with col2:
        seq_length = st.number_input(
            "Window length (timesteps)",
            min_value=10,
            max_value=500,
            value=int(config["window"]["seq_length"]),
            step=10,
        )
        stride = st.number_input(
            "Window stride",
            min_value=1,
            max_value=100,
            value=int(config["window"]["stride"]),
            step=1,
        )
    with col3:
        seed = st.number_input(
            "Random seed",
            value=int(config["data"]["random_seed"]),
            step=1,
        )

    if st.button("Generate telemetry", type="primary"):
        config["data"]["n_samples"] = int(n_samples)
        config["data"]["random_seed"] = int(seed)
        config["anomaly"]["anomaly_frac"] = float(anomaly_frac)
        config["window"]["seq_length"] = int(seq_length)
        config["window"]["stride"] = int(stride)

        with st.spinner("Generating telemetry..."):
            df, labels = generate_telemetry(config)

        st.session_state.telemetry_df = df
        st.session_state.labels_df = labels

        n_anomalies = int(labels["label"].sum())
        st.success(
            f"Generated {len(df):,} telemetry rows and {len(labels):,} windows. "
            f"Anomalous windows: {n_anomalies:,} / {len(labels):,} "
            f"({100.0 * n_anomalies / len(labels):.1f}%)"
        )

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<h3>Telemetry preview</h3>', unsafe_allow_html=True)
        st.dataframe(df.head(10), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<h3>Sensor overview</h3>', unsafe_allow_html=True)
        fig, axes = plt.subplots(
            len(config["data"]["sensors"]),
            1,
            figsize=(10, 2 * len(config["data"]["sensors"])),
            sharex=True,
        )
        if len(config["data"]["sensors"]) == 1:
            axes = [axes]
        for ax, spec in zip(axes, config["data"]["sensors"]):
            ax.plot(df[spec["name"]], linewidth=0.8, alpha=0.85, color="#3b82f6")
            ax.set_ylabel(f"{spec['name']} ({spec['unit']})", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.2, color="#2a3036")
            ax.set_facecolor("#111519")
            ax.spines["bottom"].set_color("#2a3036")
            ax.spines["top"].set_color("#2a3036")
            ax.spines["left"].set_color("#2a3036")
            ax.spines["right"].set_color("#2a3036")
            ax.tick_params(colors="#8b949e")
            ax.yaxis.label.set_color("#8b949e")
        axes[-1].set_xlabel("Timestamp", fontsize=9)
        axes[-1].tick_params(colors="#8b949e")
        fig.patch.set_facecolor("#111519")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Page 2: Model Training
# ---------------------------------------------------------------------------
elif page == "2. Model Training":
    st.markdown('<div class="page-title">2. Model Training</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Train the LSTM autoencoder on normal telemetry windows only. '
        'The model learns to reconstruct normal behavior; anomalous windows produce higher reconstruction error.</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.telemetry_df is None:
        st.markdown(
            '<div class="panel"><div style="color: var(--text-muted);">No telemetry data loaded. '
            'Generate data in Section 1 before training.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        config = load_config(CONFIG_PATH)
        model_cfg = config["model"]

        col1, col2 = st.columns(2)
        with col1:
            latent_dim = st.number_input(
                "Latent dimension",
                min_value=4,
                max_value=128,
                value=int(model_cfg["latent_dim"]),
                step=4,
            )
            lstm_units = st.number_input(
                "LSTM units",
                min_value=16,
                max_value=256,
                value=int(model_cfg["lstm_units"]),
                step=16,
            )
            epochs = st.number_input(
                "Epochs",
                min_value=1,
                max_value=200,
                value=int(model_cfg["epochs"]),
                step=5,
            )
        with col2:
            batch_size = st.number_input(
                "Batch size",
                min_value=16,
                max_value=512,
                value=int(model_cfg["batch_size"]),
                step=16,
            )
            lr = st.number_input(
                "Learning rate",
                min_value=0.0001,
                max_value=0.1,
                value=float(model_cfg["learning_rate"]),
                step=0.0001,
                format="%.4f",
            )
            threshold_pct = st.number_input(
                "Threshold percentile",
                min_value=80,
                max_value=99,
                value=int(config["anomaly"]["threshold_percentile"]),
                step=1,
            )

        use_keras = st.checkbox(
            "Use TensorFlow/Keras backend",
            value=False,
            help="Requires TensorFlow installed. Otherwise uses the NumPy implementation.",
        )

        if st.button("Train model", type="primary"):
            df = st.session_state.telemetry_df
            labels = st.session_state.labels_df
            feature_cols = [s["name"] for s in config["data"]["sensors"]]
            win_cfg = config["window"]

            # Build windows from full telemetry
            data = df[feature_cols].values
            n = len(data)
            n_windows = (n - win_cfg["seq_length"]) // win_cfg["stride"] + 1
            X_all = np.zeros((n_windows, win_cfg["seq_length"], len(feature_cols)))
            for i in range(n_windows):
                start = i * win_cfg["stride"]
                X_all[i] = data[start:start + win_cfg["seq_length"]]

            # Train only on normal windows
            label_map = labels.set_index("window_id")["label"].to_dict()
            normal_idxs = [i for i in range(n_windows) if label_map.get(i, 0) == 0]
            X_train = X_all[normal_idxs]

            st.info(
                f"Training on {X_train.shape[0]:,} normal windows "
                f"(excluded {n_windows - X_train.shape[0]:,} anomalous windows)"
            )

            mc = ModelConfig(
                seq_length=win_cfg["seq_length"],
                n_features=len(feature_cols),
                latent_dim=int(latent_dim),
                lstm_units=int(lstm_units),
                dropout=float(model_cfg["dropout"]),
                learning_rate=float(lr),
                epochs=int(epochs),
                batch_size=int(batch_size),
            )

            progress_bar = st.progress(0)
            status_text = st.empty()

            # KerasLSTMAutoencoder.__init__ does NOT accept epochs/batch_size —
            # those go to fit(). NumPyLSTMAutoencoder.__init__ does accept them.
            keras_kwargs = {
                k: v for k, v in mc.__dict__.items()
                if k not in ("epochs", "batch_size")
            }

            if use_keras:
                try:
                    model = LSTMAutoencoder(use_keras=True, **keras_kwargs)
                except ImportError as exc:
                    st.error(
                        "TensorFlow is not installed in this environment. "
                        "Either uncheck 'Use TensorFlow/Keras backend' to use NumPy, "
                        "or install TensorFlow with: `pip install tensorflow`"
                    )
                    st.stop()

                # Keras path: use model.fit() (fast, TensorFlow-powered)
                fit_kwargs = dict(epochs=mc.epochs, batch_size=mc.batch_size, verbose=0)
                model.fit(X_train, **fit_kwargs)
            else:
                # NumPy path: manual backprop loop
                model = LSTMAutoencoder(use_keras=False, **mc.__dict__)
                n = X_train.shape[0]
                lr_val = mc.learning_rate
                for epoch in range(mc.epochs):
                    perm = model.rng.permutation(n)
                    epoch_loss = 0.0
                    for start in range(0, n, mc.batch_size):
                        batch_idx = perm[start:start + mc.batch_size]
                        model._zero_grads()
                        batch_loss = 0.0
                        for i in batch_idx:
                            recon, cache = model.forward(X_train[i])
                            batch_loss += np.mean((X_train[i] - recon) ** 2)
                            model._accumulate_gradients(X_train[i], X_train[i], recon, cache)
                        batch_loss /= len(batch_idx)
                        epoch_loss += batch_loss * len(batch_idx)
                        for comp in [
                            model.encoder.cell,
                            model.latent_to_h,
                            model.latent_to_c,
                            model.decoder.cell,
                            model.output_dense,
                        ]:
                            comp.W -= lr_val * comp.dW / len(batch_idx)
                            comp.b -= lr_val * comp.db / len(batch_idx)
                    epoch_loss /= n
                    model.history["loss"].append(epoch_loss)
                    progress_bar.progress((epoch + 1) / mc.epochs)
                    status_text.text(f"Epoch {epoch + 1}/{mc.epochs} — loss: {epoch_loss:.6f}")

            # Threshold from training-window reconstruction errors
            train_errors = model.reconstruction_error(X_train)
            threshold = float(np.percentile(train_errors, threshold_pct))

            st.session_state.model = model
            st.session_state.model_config = mc
            st.session_state.threshold = threshold
            st.session_state.threshold_pct = threshold_pct

            # Persist artifacts
            os.makedirs("models", exist_ok=True)
            os.makedirs("configs", exist_ok=True)
            mc.save("models/config.json")
            model.save_weights("models/weights.npz")
            with open("configs/threshold.json", "w") as f:
                json.dump(
                    {"threshold": threshold, "percentile": threshold_pct},
                    f,
                    indent=2,
                )

            st.success("Training complete.")
            st.info(f"Anomaly threshold (p{threshold_pct}): {threshold:.6f}")

            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<h3>Training loss</h3>', unsafe_allow_html=True)
            # Extract loss history regardless of backend (Keras History vs NumPy dict)
            if use_keras and hasattr(model.history, "history"):
                loss_history = model.history.history.get("loss", [])
            else:
                loss_history = model.history.get("loss", [])

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(loss_history, marker="o", linewidth=1.5, color="#3b82f6")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("MSE Loss")
            ax.set_title("Training Loss Curve", fontsize=10, color="#e8eaed")
            ax.grid(True, alpha=0.2, color="#2a3036")
            ax.set_facecolor("#111519")
            ax.spines["bottom"].set_color("#2a3036")
            ax.spines["top"].set_color("#2a3036")
            ax.spines["left"].set_color("#2a3036")
            ax.spines["right"].set_color("#2a3036")
            ax.tick_params(colors="#8b949e")
            ax.yaxis.label.set_color("#8b949e")
            ax.xaxis.label.set_color("#8b949e")
            fig.patch.set_facecolor("#111519")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Page 3: Anomaly Detection
# ---------------------------------------------------------------------------
elif page == "3. Anomaly Detection":
    st.markdown('<div class="page-title">3. Anomaly Detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Score held-out telemetry windows and flag those exceeding the '
        'learned reconstruction-error threshold.</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.model is None or st.session_state.telemetry_df is None:
        st.markdown(
            '<div class="panel"><div style="color: var(--text-muted);">No model or telemetry data loaded. '
            'Train a model in Section 2 before running detection.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        config = load_config(CONFIG_PATH)
        df = st.session_state.telemetry_df
        labels = st.session_state.labels_df
        model = st.session_state.model
        threshold = st.session_state.threshold
        feature_cols = [s["name"] for s in config["data"]["sensors"]]
        win_cfg = config["window"]

        n = len(df)
        train_end = int(n * config["data"]["train_frac"])
        test_df = df.iloc[train_end:]

        data = test_df[feature_cols].values
        n_test_windows = (len(data) - win_cfg["seq_length"]) // win_cfg["stride"] + 1
        X_test = np.zeros((n_test_windows, win_cfg["seq_length"], len(feature_cols)))
        for i in range(n_test_windows):
            start = i * win_cfg["stride"]
            X_test[i] = data[start:start + win_cfg["seq_length"]]

        test_start_window = train_end // win_cfg["stride"]
        label_subset = labels.iloc[
            test_start_window : test_start_window + n_test_windows
        ].reset_index(drop=True)

        if st.button("Run detection", type="primary"):
            with st.spinner("Scoring windows..."):
                errors = model.reconstruction_error(X_test)
                predictions = (errors > threshold).astype(int)

            results = pd.DataFrame(
                {
                    "window_id": label_subset["window_id"],
                    "start_index": label_subset["start_index"],
                    "end_index": label_subset["end_index"],
                    "true_label": label_subset["label"],
                    "anomaly_type": label_subset["anomaly_type"],
                    "reconstruction_error": errors,
                    "predicted_label": predictions,
                }
            )
            st.session_state.results_df = results

            n_flagged = int(predictions.sum())
            n_true = int(label_subset["label"].sum())
            st.success(
                f"Flagged {n_flagged:,} / {n_test_windows:,} windows as anomalies "
                f"({100.0 * n_flagged / n_test_windows:.1f}%)"
            )
            st.info(f"True anomalies in test set: {n_true:,}")

            # Metrics
            y_true = results["true_label"].values
            y_pred = results["predicted_label"].values
            tp = int(((y_pred == 1) & (y_true == 1)).sum())
            fp = int(((y_pred == 1) & (y_true == 0)).sum())
            fn = int(((y_pred == 0) & (y_true == 1)).sum())
            tn = int(((y_pred == 0) & (y_true == 0)).sum())
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Precision", f"{precision:.3f}")
            m2.metric("Recall", f"{recall:.3f}")
            m3.metric("F1 Score", f"{f1:.3f}")
            m4.metric("Threshold", f"{threshold:.2f}")
            m5.metric("Windows flagged", f"{n_flagged:,}")

            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<h3>Confusion matrix</h3>', unsafe_allow_html=True)
            cm_col1, cm_col2, cm_col3 = st.columns(3)
            with cm_col1:
                st.markdown('<div class="confusion-header">Predicted Normal</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="confusion-cell tn">{tn:,}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="confusion-cell fn">{fn:,}</div>', unsafe_allow_html=True)
            with cm_col2:
                st.markdown('<div class="confusion-header">Predicted Anomaly</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="confusion-cell fp">{fp:,}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="confusion-cell tp">{tp:,}</div>', unsafe_allow_html=True)
            with cm_col3:
                st.markdown('<div class="confusion-header">Actual Normal</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="confusion-cell">{tn + fp:,}</div>', unsafe_allow_html=True)
                st.markdown('<div class="confusion-header">Actual Anomaly</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="confusion-cell">{fn + tp:,}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<h3>Results preview</h3>', unsafe_allow_html=True)
            st.dataframe(results.head(20), use_container_width=True)

            csv = results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download detection results (CSV)",
                data=csv,
                file_name="anomaly_results.csv",
                mime="text/csv",
            )
            st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Page 4: Evaluation
# ---------------------------------------------------------------------------
elif page == "4. Evaluation":
    st.markdown('<div class="page-title">4. Evaluation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Review detection performance, threshold sensitivity, and reconstruction '
        'error distributions.</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.results_df is None:
        st.markdown(
            '<div class="panel"><div style="color: var(--text-muted);">No detection results loaded. '
            'Run anomaly detection in Section 3 first.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        results = st.session_state.results_df
        threshold = st.session_state.threshold

        errors = results["reconstruction_error"].values
        y_true = results["true_label"].values
        y_pred = results["predicted_label"].values

        def metrics_at(thr):
            pred = (errors > thr).astype(int)
            tp = int(((pred == 1) & (y_true == 1)).sum())
            fp = int(((pred == 1) & (y_true == 0)).sum())
            fn = int(((pred == 0) & (y_true == 1)).sum())
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            return precision, recall, f1, tp, fp, fn

        # Interactive threshold slider
        p_min, p_max = float(np.percentile(errors, 50)), float(np.percentile(errors, 99.9))
        current_pct = st.session_state.get("threshold_pct", 95)

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<h3>Threshold tuning</h3>', unsafe_allow_html=True)
        new_pct = st.slider(
            "Threshold percentile",
            min_value=50,
            max_value=99,
            value=int(current_pct),
            step=1,
            help="Adjust the percentile of reconstruction errors used as the anomaly threshold.",
        )
        new_threshold = float(np.percentile(errors, new_pct))
        p, r, f1, tp, fp, fn = metrics_at(new_threshold)
        tn = len(errors) - tp - fp - fn

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precision", f"{p:.3f}")
        m2.metric("Recall", f"{r:.3f}")
        m3.metric("F1 Score", f"{f1:.3f}")
        m4.metric("Threshold", f"{new_threshold:.4f}")

        st.session_state.threshold = new_threshold
        st.session_state.threshold_pct = new_pct
        st.markdown('</div>', unsafe_allow_html=True)

        # Performance summary
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<h3>Confusion matrix</h3>', unsafe_allow_html=True)
        cm_col1, cm_col2, cm_col3 = st.columns(3)
        with cm_col1:
            st.markdown('<div class="confusion-header">Predicted Normal</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="confusion-cell tn">{tn:,}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="confusion-cell fn">{fn:,}</div>', unsafe_allow_html=True)
        with cm_col2:
            st.markdown('<div class="confusion-header">Predicted Anomaly</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="confusion-cell fp">{fp:,}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="confusion-cell tp">{tp:,}</div>', unsafe_allow_html=True)
        with cm_col3:
            st.markdown('<div class="confusion-header">Actual Normal</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="confusion-cell">{tn + fp:,}</div>', unsafe_allow_html=True)
            st.markdown('<div class="confusion-header">Actual Anomaly</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="confusion-cell">{fn + tp:,}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Plots
        if PLOTLY_AVAILABLE:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<h3>Reconstruction errors by window</h3>', unsafe_allow_html=True)
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(len(errors))),
                y=errors,
                mode="lines",
                name="Reconstruction error",
                line=dict(color="#3b82f6", width=1),
                hovertemplate="Window %{x}<br>Error: %{y:.4f}<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=list(range(len(errors))),
                y=[new_threshold] * len(errors),
                mode="lines",
                name=f"Threshold ({new_threshold:.4f})",
                line=dict(color="#ef4444", width=2, dash="dash"),
                hovertemplate="Threshold: %{y:.4f}<extra></extra>",
            ))
            anomaly_idx = np.where((errors > new_threshold).astype(int) == 1)[0]
            fig.add_trace(go.Scatter(
                x=list(anomaly_idx),
                y=errors[anomaly_idx],
                mode="markers",
                name="Predicted anomaly",
                marker=dict(color="#f59e0b", size=6, symbol="diamond"),
                hovertemplate="Window %{x}<br>Error: %{y:.4f}<extra></extra>",
            ))
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111519",
                plot_bgcolor="#111519",
                font=dict(color="#e8eaed", size=11),
                xaxis=dict(title="Window index", gridcolor="#2a3036"),
                yaxis=dict(title="Reconstruction error (MSE)", gridcolor="#2a3036"),
                legend=dict(font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=60, r=20, t=40, b=60),
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown('<h3>Error distribution</h3>', unsafe_allow_html=True)
            normal_errors = errors[y_true == 0]
            anomalous_errors = errors[y_true == 1]
            fig2 = go.Figure()
            fig2.add_trace(go.Histogram(
                x=normal_errors,
                name="Normal",
                marker_color="#3b82f6",
                opacity=0.6,
                nbinsx=40,
                histnorm="density",
            ))
            fig2.add_trace(go.Histogram(
                x=anomalous_errors,
                name="Anomalous",
                marker_color="#f59e0b",
                opacity=0.6,
                nbinsx=40,
                histnorm="density",
            ))
            fig2.add_vline(
                x=new_threshold,
                line=dict(color="#ef4444", width=2, dash="dash"),
                annotation_text="Threshold",
                annotation_position="top left",
            )
            fig2.update_layout(
                barmode="overlay",
                template="plotly_dark",
                paper_bgcolor="#111519",
                plot_bgcolor="#111519",
                font=dict(color="#e8eaed", size=11),
                xaxis=dict(title="Reconstruction error (MSE)", gridcolor="#2a3036"),
                yaxis=dict(title="Density", gridcolor="#2a3036"),
                legend=dict(font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=60, r=20, t=40, b=60),
                height=400,
            )
            st.plotly_chart(fig2, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # Threshold sensitivity
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<h3>Threshold sensitivity (F1 search)</h3>', unsafe_allow_html=True)
            candidate_thresholds = np.percentile(errors, np.linspace(50, 99.9, 50))
            best = None
            sensitivity_rows = []
            for c in candidate_thresholds:
                p_c, r_c, f1_c, tp_c, fp_c, fn_c = metrics_at(float(c))
                sensitivity_rows.append(
                    {
                        "threshold": f"{c:.2f}",
                        "precision": f"{p_c:.3f}",
                        "recall": f"{r_c:.3f}",
                        "f1": f"{f1_c:.3f}",
                    }
                )
                if best is None or f1_c > best[0]:
                    best = (f1_c, float(c), p_c, r_c)

            if best:
                st.info(
                    f"Best F1: {best[0]:.3f} at threshold {best[1]:.4f} "
                    f"(precision: {best[2]:.3f}, recall: {best[3]:.3f})"
                )

            st.dataframe(
                pd.DataFrame(sensitivity_rows),
                use_container_width=True,
                hide_index=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            # Fallback to matplotlib
            col1, col2 = st.columns(2)
            with col1:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown('<h3>Reconstruction Errors by Window</h3>', unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.plot(errors, linewidth=0.8, alpha=0.85, label="Reconstruction error", color="#3b82f6")
                ax.axhline(
                    new_threshold,
                    color="#ef4444",
                    linestyle="--",
                    linewidth=1.2,
                    label=f"Threshold ({new_threshold:.4f})",
                )
                anomaly_idx = np.where((errors > new_threshold).astype(int) == 1)[0]
                ax.scatter(
                    anomaly_idx,
                    errors[anomaly_idx],
                    color="#f59e0b",
                    s=10,
                    label="Predicted anomaly",
                    zorder=3,
                )
                ax.set_xlabel("Window index")
                ax.set_ylabel("Reconstruction error (MSE)")
                ax.legend(fontsize=8, loc="upper right")
                ax.grid(True, alpha=0.2, color="#2a3036")
                ax.set_facecolor("#111519")
                ax.spines["bottom"].set_color("#2a3036")
                ax.spines["top"].set_color("#2a3036")
                ax.spines["left"].set_color("#2a3036")
                ax.spines["right"].set_color("#2a3036")
                ax.tick_params(colors="#8b949e")
                ax.yaxis.label.set_color("#8b949e")
                ax.xaxis.label.set_color("#8b949e")
                fig.patch.set_facecolor("#111519")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with col2:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown('<h3>Error Distribution</h3>', unsafe_allow_html=True)
                normal_errors = errors[y_true == 0]
                anomalous_errors = errors[y_true == 1]
                fig2, ax2 = plt.subplots(figsize=(6, 4))
                ax2.hist(
                    normal_errors,
                    bins=40,
                    alpha=0.6,
                    label="Normal",
                    color="#3b82f6",
                    density=True,
                )
                ax2.hist(
                    anomalous_errors,
                    bins=40,
                    alpha=0.6,
                    label="Anomalous",
                    color="#f59e0b",
                    density=True,
                )
                ax2.axvline(new_threshold, color="#ef4444", linestyle="--", label="Threshold")
                ax2.set_xlabel("Reconstruction error (MSE)")
                ax2.set_ylabel("Density")
                ax2.legend(fontsize=8)
                ax2.grid(True, alpha=0.2, color="#2a3036")
                ax2.set_facecolor("#111519")
                ax2.spines["bottom"].set_color("#2a3036")
                ax2.spines["top"].set_color("#2a3036")
                ax2.spines["left"].set_color("#2a3036")
                ax2.spines["right"].set_color("#2a3036")
                ax2.tick_params(colors="#8b949e")
                ax2.yaxis.label.set_color("#8b949e")
                ax2.xaxis.label.set_color("#8b949e")
                fig2.patch.set_facecolor("#111519")
                fig2.tight_layout()
                st.pyplot(fig2, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Threshold sensitivity
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<h3>Threshold sensitivity (F1 search)</h3>', unsafe_allow_html=True)
            candidate_thresholds = np.percentile(errors, np.linspace(50, 99.9, 50))
            best = None
            sensitivity_rows = []
            for c in candidate_thresholds:
                p_c, r_c, f1_c, tp_c, fp_c, fn_c = metrics_at(float(c))
                sensitivity_rows.append(
                    {
                        "threshold": f"{c:.2f}",
                        "precision": f"{p_c:.3f}",
                        "recall": f"{r_c:.3f}",
                        "f1": f"{f1_c:.3f}",
                    }
                )
                if best is None or f1_c > best[0]:
                    best = (f1_c, float(c), p_c, r_c)

            if best:
                st.info(
                    f"Best F1: {best[0]:.3f} at threshold {best[1]:.4f} "
                    f"(precision: {best[2]:.3f}, recall: {best[3]:.3f})"
                )

            st.dataframe(
                pd.DataFrame(sensitivity_rows),
                use_container_width=True,
                hide_index=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)

st.markdown(
    """
    <div class="footer">
        Spacecraft Anomaly Detection — LSTM autoencoder.
        Synthetic telemetry modeled on NASA SMAP / Curiosity rover sensor profiles.
    </div>
    """,
    unsafe_allow_html=True,
)