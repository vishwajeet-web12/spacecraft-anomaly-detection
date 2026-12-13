"""
Spacecraft Anomaly Detection: Streamlit app.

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
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.telemetry_generator import generate_telemetry, has_stuck_sensor, load_config, scale_sensors
from models.lstm_autoencoder import LSTMAutoencoder, ModelConfig

CONFIG_PATH = "configs/config.yaml"
BLUE, AMBER, RED = "#60a5fa", "#f59e0b", "#ef4444"

# Fill these in with your own words. Empty entries are hidden.
ABOUT = {
    "name": "Vishwajeet",
    "why": (
        "Spacecraft send far more readings than anyone can watch by hand, and examples of "
        "real failures are rare. I wanted to see how far a model could get by learning only "
        "what normal looks like."
    ),
    "hardest": (
        "Getting the model to learn at all. At first its training error barely moved and it "
        "did no better than a very simple check. Fixing the simulated data and the training "
        "method helped, but it still missed sensors stuck on one value, so I added a plain "
        "rule for those."
    ),
    "next": (
        "Test on real spacecraft telemetry, reduce the false alarms, and repeat the "
        "comparison over several simulated datasets instead of relying on one."
    ),
    "github": "",     # Full https:// link
    "linkedin": "",   # Full https:// link
}

PAGES = ["Overview", "1. Create data", "2. Train", "3. Detect", "4. Evaluate"]

st.set_page_config(page_title="Spacecraft Anomaly Detection", page_icon="🛰️", layout="wide")

state = st.session_state
for key in ("df", "labels", "windows_cfg", "model", "train_errors", "threshold_pct",
            "loss", "results"):
    state.setdefault(key, None)


# ---------- Helpers ----------
def make_windows(data: np.ndarray, length: int, stride: int) -> np.ndarray:
    count = max(0, (len(data) - length) // stride + 1)
    out = np.zeros((count, length, data.shape[1]))
    for i in range(count):
        out[i] = data[i * stride : i * stride + length]
    return out


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def threshold_at(pct: int) -> float:
    """The alarm level always comes from normal training data, never from test data."""
    return float(np.percentile(state.train_errors, pct))


def style(fig: go.Figure, x: str, y: str, height: int = 360) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title=x, yaxis_title=y, legend=dict(orientation="h", y=1.12))
    return fig


def go_to(page: str) -> None:
    state.page = page


def next_step(label: str, page: str) -> None:
    st.button(label, type="primary", on_click=go_to, args=(page,))


def need(ready: bool, message: str, page: str) -> None:
    if not ready:
        st.info(message)
        next_step(f"Go to {page}", page)
        st.stop()


def show_outcomes(m: dict) -> None:
    c = st.columns(3)
    c[0].metric("Faults caught", f"{m['tp']:,} of {m['tp'] + m['fn']:,}",
                help="Recall: the share of real faults that raised an alarm.")
    c[1].metric("False alarms", f"{m['fp']:,}", help="Normal windows that were flagged by mistake.")
    c[2].metric("Alarms that were real",
                f"{m['precision']:.0%}" if m["tp"] + m["fp"] else "No alarms",
                help="Precision: when the system raised an alarm, how often it was right.")


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### Spacecraft Anomaly Detection")
    st.radio("Page", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    st.caption("Progress")
    for done, label in ((state.df is not None, "Data created"),
                        (state.model is not None, "Model trained"),
                        (state.results is not None, "Test data checked")):
        st.write(("✅ " if done else "⬜ ") + label)
    st.divider()
    if ABOUT["name"]:
        st.caption(f"Built by {ABOUT['name']}")
    for field, label in (("github", "GitHub"), ("linkedin", "LinkedIn")):
        if ABOUT[field]:
            st.link_button(label, ABOUT[field])


page = state.page

# ---------- Overview ----------
if page == "Overview":
    st.title("Can we spot a failing sensor without ever being shown a failure?")
    st.write(
        "Spacecraft send back a constant stream of sensor readings. This project learns what "
        "normal readings look like, then raises an alarm when new readings stop matching. "
        "The data here is simulated, with faults added on purpose so the results can be checked."
    )
    for col, (head, body) in zip(st.columns(3), (
        ("Learn normal", "The model studies only fault-free stretches of data."),
        ("Measure surprise", "It tries to redraw each new stretch. A poor redraw is suspicious."),
        ("Raise the alarm", "Surprising stretches, and sensors stuck on one value, are flagged "
                            "for a person to check."),
    )):
        with col.container(border=True):
            st.subheader(head)
            st.write(body)
    notes = [(t, ABOUT[k]) for k, t in (("why", "Why I built it"),
             ("hardest", "The hardest part"), ("next", "What I would change")) if ABOUT[k]]
    for title, text in notes:
        st.subheader(title)
        st.write(text)
    next_step("Start: create the data", "1. Create data")

# ---------- 1. Data ----------
elif page == "1. Create data":
    st.title("Create the telemetry")
    st.write("Simulate sensor readings containing drift, spikes, dropouts and bursts of noise.")
    config = load_config(CONFIG_PATH)

    with st.form("data_form"):
        n_samples = st.number_input("Number of readings", 1000, 200000,
                                    int(config["data"]["n_samples"]), 1000)
        frac = st.slider("Share of data with faults", 0.0, 0.5,
                         float(config["anomaly"]["anomaly_frac"]), 0.01)
        with st.expander("Advanced settings"):
            length = st.number_input("Readings per window", 10, 500,
                                     int(config["window"]["seq_length"]), 10)
            stride = st.number_input("Step between windows", 1, 100,
                                     int(config["window"]["stride"]))
            seed = st.number_input("Random seed", value=int(config["data"]["random_seed"]), step=1)
        submitted = st.form_submit_button("Create data", type="primary")

    if submitted:
        config["data"].update(n_samples=int(n_samples), random_seed=int(seed))
        config["anomaly"]["anomaly_frac"] = float(frac)
        config["window"].update(seq_length=int(length), stride=int(stride))
        with st.spinner("Creating telemetry..."):
            state.df, state.labels = generate_telemetry(config)
        state.windows_cfg = dict(config["window"])
        # New data makes any earlier model and results out of date.
        state.model = state.results = state.train_errors = state.loss = None
        st.rerun()

    if state.df is not None:
        faults = int(state.labels["label"].sum())
        st.success(f"{len(state.df):,} readings ready. {faults:,} of {len(state.labels):,} "
                   "windows contain a fault.")
        sensors = load_config(CONFIG_PATH)["data"]["sensors"]
        for tab, spec in zip(st.tabs([s["name"] for s in sensors]), sensors):
            fig = go.Figure(go.Scatter(y=state.df[spec["name"]], line=dict(color=BLUE, width=1)))
            tab.plotly_chart(style(fig, "Reading number", spec["unit"], 300))
        with st.expander("See the first rows"):
            st.dataframe(state.df.head(10), hide_index=True)
        next_step("Next: train the model", "2. Train")

# ---------- 2. Train ----------
elif page == "2. Train":
    st.title("Teach the model what normal looks like")
    need(state.df is not None, "Create the data first.", "1. Create data")
    config = load_config(CONFIG_PATH)
    cfg = config["model"]

    with st.form("train_form"):
        epochs = st.number_input("Training rounds", 1, 200, int(cfg["epochs"]), 5)
        pct = st.slider("Alarm strictness (percentile)", 80, 99,
                        int(config["anomaly"]["threshold_percentile"]),
                        help="Higher means fewer alarms. 95 sets the alarm level above 95% "
                             "of normal training windows.")
        with st.expander("Model settings"):
            latent = st.number_input("Latent dimension", 4, 128, int(cfg["latent_dim"]), 4)
            units = st.number_input("LSTM units", 16, 256, int(cfg["lstm_units"]), 16)
            batch = st.number_input("Batch size", 16, 512, int(cfg["batch_size"]), 16)
            lr = st.number_input("Learning rate", 0.0001, 0.1, float(cfg["learning_rate"]),
                                 0.0001, format="%.4f")
            use_keras = st.checkbox("Use TensorFlow/Keras (must be installed)")
        submitted = st.form_submit_button("Train model", type="primary")

    if submitted:
        features = [s["name"] for s in config["data"]["sensors"]]
        length, stride = state.windows_cfg["seq_length"], state.windows_cfg["stride"]
        train_end = int(len(state.df) * config["data"]["train_frac"])
        # Only the training period: the later test period stays unseen.
        try:
            data = scale_sensors(state.df, state.labels, features, train_end)
        except ValueError:
            need(False, "No fault-free training readings. Lower the share of faults.",
                 "1. Create data")
        X = make_windows(data[:train_end], length, stride)
        label_map = state.labels.set_index("window_id")["label"].to_dict()
        X = X[[i for i in range(len(X)) if label_map.get(i, 0) == 0]]
        need(len(X) > 0, "No fault-free training windows. Lower the share of faults.",
             "1. Create data")

        mc = ModelConfig(seq_length=length, n_features=len(features), latent_dim=int(latent),
                         lstm_units=int(units), dropout=float(cfg["dropout"]),
                         learning_rate=float(lr), epochs=int(epochs), batch_size=int(batch))
        bar = st.progress(0.0, text=f"Training on {len(X):,} normal windows...")

        if use_keras:
            kwargs = {k: v for k, v in mc.__dict__.items() if k not in ("epochs", "batch_size")}
            try:
                model = LSTMAutoencoder(use_keras=True, **kwargs)
            except ImportError:
                st.error("TensorFlow is not installed. Untick the TensorFlow box and try again.")
                st.stop()
            model.fit(X, epochs=mc.epochs, batch_size=mc.batch_size, verbose=0)
            history = getattr(model.history, "history", model.history)
            loss = list(history.get("loss", []))
        else:
            model = LSTMAutoencoder(use_keras=False, **mc.__dict__)
            for epoch in range(mc.epochs):
                order = model.rng.permutation(len(X))
                total = 0.0
                for start in range(0, len(X), mc.batch_size):
                    idx = order[start : start + mc.batch_size]
                    model._zero_grads()
                    for i in idx:
                        recon, cache = model.forward(X[i])
                        total += np.mean((X[i] - recon) ** 2)
                        model._accumulate_gradients(X[i], X[i], recon, cache)
                    model._apply_gradients(len(idx), mc.learning_rate)
                model.history["loss"].append(total / len(X))
                bar.progress((epoch + 1) / mc.epochs, text=f"Round {epoch + 1} of {mc.epochs}")
            loss = list(model.history["loss"])

        state.model, state.loss, state.results = model, loss, None
        state.train_errors = model.reconstruction_error(X)
        state.threshold_pct = pct

        os.makedirs("models", exist_ok=True)
        os.makedirs("configs", exist_ok=True)
        mc.save("models/config.json")
        model.save_weights("models/weights.npz")
        with open("configs/threshold.json", "w") as f:
            json.dump({"threshold": threshold_at(pct), "percentile": pct}, f, indent=2)
        st.rerun()

    if state.model is not None:
        st.success(f"Model trained. Alarm level: {threshold_at(state.threshold_pct):.4f}")
        fig = go.Figure(go.Scatter(y=state.loss, x=list(range(1, len(state.loss) + 1)),
                                   mode="lines+markers", line=dict(color=BLUE)))
        st.plotly_chart(style(fig, "Training round", "Redraw error (lower is better)", 300))
        next_step("Next: check the unseen data", "3. Detect")

# ---------- 3. Detect ----------
elif page == "3. Detect":
    st.title("Check data the model has never seen")
    need(state.model is not None, "Train the model first.", "2. Train")
    config = load_config(CONFIG_PATH)

    if st.button("Run detection", type="primary"):
        features = [s["name"] for s in config["data"]["sensors"]]
        length, stride = state.windows_cfg["seq_length"], state.windows_cfg["stride"]
        train_end = int(len(state.df) * config["data"]["train_frac"])
        first = -(-train_end // stride)  # first whole window inside the test period
        data = scale_sensors(state.df, state.labels, features, train_end)
        X = make_windows(data[first * stride :], length, stride)
        labels = state.labels.iloc[first : first + len(X)].reset_index(drop=True)
        need(len(labels) > 0, "The test period is shorter than one window.", "1. Create data")
        with st.spinner("Checking windows..."):
            errors = state.model.reconstruction_error(X[: len(labels)])
            stuck = has_stuck_sensor(X[: len(labels)])
        state.results = labels[["window_id", "start_index", "end_index", "anomaly_type"]].assign(
            true_label=labels["label"], reconstruction_error=errors, stuck_sensor=stuck)

    if state.results is not None:
        level = threshold_at(state.threshold_pct)
        r = state.results.assign(
            predicted_label=((state.results["reconstruction_error"] > level)
                             | state.results["stuck_sensor"]).astype(int))
        show_outcomes(scores(r["true_label"].values, r["predicted_label"].values))
        flagged = r[r["predicted_label"] == 1]
        fig = go.Figure(go.Scatter(x=r["start_index"], y=r["reconstruction_error"],
                                   name="Surprise score", line=dict(color=BLUE, width=1)))
        fig.add_trace(go.Scatter(x=flagged["start_index"], y=flagged["reconstruction_error"],
                                 mode="markers", name="Alarm",
                                 marker=dict(color=AMBER, symbol="diamond", size=8)))
        fig.add_hline(y=level, line=dict(color=RED, dash="dash"))
        fig.update_yaxes(type="log")
        st.plotly_chart(style(fig, "Window start (reading number)", "Surprise score (log scale)"))
        st.caption("The dashed red line is the alarm level.")
        st.download_button("Download results (CSV)", r.to_csv(index=False).encode(),
                           "anomaly_results.csv", "text/csv")
        next_step("Next: see where it struggles", "4. Evaluate")

# ---------- 4. Evaluate ----------
elif page == "4. Evaluate":
    st.title("Where does it succeed, and where does it miss?")
    need(state.results is not None, "Run detection first.", "3. Detect")
    errors = state.results["reconstruction_error"].values
    truth = state.results["true_label"].values
    stuck = state.results["stuck_sensor"].values

    pct = st.slider("Try a different strictness", 50, 99, int(state.threshold_pct),
                    help="A what-if view. It does not change the saved alarm level.")
    level = threshold_at(pct)
    pred = ((errors > level) | stuck).astype(int)
    m = scores(truth, pred)
    show_outcomes(m)
    st.caption(f"F1 score {m['f1']:.3f} · alarm level {level:.4f} · "
               f"{m['tn']:,} normal windows correctly left alone")

    faults = state.results.assign(caught=pred)[truth == 1]
    if len(faults):
        st.subheader("Caught, by type of fault")
        table = faults.groupby("anomaly_type")["caught"].agg(["sum", "count"]).reset_index()
        table["share"] = table["sum"] / table["count"]
        st.dataframe(table, hide_index=True, column_config={
            "anomaly_type": "Fault type", "sum": "Caught", "count": "Total",
            "share": st.column_config.ProgressColumn("Share caught", min_value=0.0,
                                                     max_value=1.0, format="percent")})

    st.subheader("How well do the two groups separate?")
    # Scores span several powers of ten, so group them on a logarithmic scale.
    logs = np.log10(np.clip(errors, 1e-6, None))
    edges = np.linspace(min(logs.min(), np.log10(level)), logs.max() + 1e-9, 41)
    fig = go.Figure()
    for mask, name, color in ((truth == 0, "Normal", BLUE), (truth == 1, "Faulty", AMBER)):
        counts = np.histogram(logs[mask], edges)[0]
        fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, width=np.diff(edges),
                             y=100 * counts / max(mask.sum(), 1), name=name,
                             marker_color=color, opacity=0.65,
                             customdata=10 ** np.column_stack([edges[:-1], edges[1:]]),
                             hovertemplate="Score %{customdata[0]:.3g} to "
                                           "%{customdata[1]:.3g}<br>%{y:.1f}% of group"))
    fig.update_layout(barmode="overlay")
    fig.add_vline(x=float(np.log10(level)), line=dict(color=RED, dash="dash"),
                  annotation_text="Alarm level")
    ticks = np.arange(np.floor(edges[0]), np.ceil(edges[-1]) + 1)
    fig.update_xaxes(tickvals=ticks, ticktext=[f"{10 ** t:g}" for t in ticks])
    st.plotly_chart(style(fig, "Surprise score (each step is 10 times larger)",
                          "Share of group (%)"))

    with st.expander("Compare every strictness level"):
        st.caption("Uses the test answers, so picking the best row here would overstate "
                   "real-world performance.")
        rows = []
        for p in range(50, 100):
            s = scores(truth, ((errors > threshold_at(p)) | stuck).astype(int))
            rows.append({"Strictness": p, "Precision": round(s["precision"], 3),
                         "Recall": round(s["recall"], 3), "F1": round(s["f1"], 3)})
        st.dataframe(pd.DataFrame(rows), hide_index=True)

st.divider()
st.caption("Simulated telemetry. A portfolio project, not flight software.")
