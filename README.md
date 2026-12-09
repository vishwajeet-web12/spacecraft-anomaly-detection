Spacecraft Anomaly Detection Project
Project Summary

This project delivers a complete, end-to-end system for unsupervised anomaly detection on spacecraft telemetry data. The core capability uses an LSTM autoencoder trained exclusively on nominal (normal) sensor windows; anomalous windows produce significantly higher reconstruction error, enabling automated flagging for ground-based review.

The implementation spans four interconnected components: synthetic data generation with physically-motivated anomaly types, model training using both TensorFlow/Keras and pure-Numpy backpropagation, real-time anomaly scoring via a web interface, and comprehensive evaluation with threshold tuning and performance visualization.

Problem Addressed

Spacecraft operations generate continuous telemetry streams from diverse sensors—battery voltage, motor temperature, gyroscope axes, solar current. Detecting deviations from normal operation is critical for mission safety, but labeled anomaly data is rarely available on orbit. This project demonstrates a practical approach: train on normal-only data, score held-out windows, and surface candidates for operator review.

What Was Implemented
Data Generation Module (data/telemetry_generator.py)

Creates synthetic telemetry datasets with four injected anomaly types:

Sensor drift: Gradual voltage shift over a window of timesteps
Spike: Transient voltage surge lasting several steps
Dropout: Complete loss of one sensor channel for a subset of steps
Noise burst: Added Gaussian white noise exceeding normal variance

The generator produces two CSV files:

telemetry.csv — raw time-series data with timestamps and five sensor channels
anomaly_labels.csv — window-level labels identifying anomaly type or normal operation

Key parameters controllable via configs/config.yaml:

Total timesteps and anomaly fraction
Window length (seq_length) and stride for sliding-window extraction
Sensor definitions with names and units
Random seed for reproducibility
Model Architecture (models/lstm_autoencoder.py)

Two complementary implementations:

NumPy version (NumPyLSTMAutoencoder): Pure Python/Numpy backpropagation-through-time. Includes custom LSTMCell, LSTMRecurrent, and Dense classes with gradient updates manually applied. Accepts epochs, batch_size, and learning_rate in the constructor. Useful for environments where TensorFlow is unavailable or for educational study of the learning dynamics.

TensorFlow/Keras version (KerasLSTMAutoencoder): Wrapper around tf.keras.layers.LSTM and tf.keras.Model. Compiles with mean-squared-error loss and the Adam optimizer. Training uses model.fit(). The constructor does not accept epochs or batch_size; those are passed to fit(). Requires tensorflow to be installed.

Both implementations expose a consistent API:

forward(x) — returns reconstructed output and cache for gradient accumulation
reconstruction_error(x) — per-window MSE between input and reconstruction
fit(x, **kwargs) — training method (backend-dependent)
save_weights(path) / load_weights(path) — persistence
history attribute — training loss curve

A factory function LSTMAutoencoder(config, use_keras=True/False) selects the backend at instantiation time.

Training Script (training/train.py)

Orchestrates the training workflow:

Loads config and generates windowed data from full telemetry
Filters to normal-only windows for training (anomalous windows excluded)
Instantiates the model (Keras or NumPy as configured)
Trains and computes reconstruction-error threshold from the 95th percentile of training-window errors
Persists model weights, config, and threshold to disk
Streamlit Dashboard (streamlit_app.py)

A four-page professional application with mission-control aesthetic styling (dark theme, custom metrics, color-coded confusion matrix, Plotly charts). The page flow is:

Page 1 — Data Generation

Sliders and inputs for sample count, anomaly fraction, window size, stride, and random seed
Button to generate telemetry; preview of generated sensor data and line plots per channel
Saves data/telemetry.csv and data/anomaly_labels.csv into session state

Page 2 — Model Training

Hyperparameter controls: latent dimension, LSTM units, dropout, learning rate, epochs, batch size
Checkbox to select Keras (TensorFlow) or NumPy backend
Train button initiates training with a progress bar; displays loss curve per epoch
Threshold percentile selector (default 95)
On completion, stores model, config, and threshold in session state; downloads artifacts

Page 3 — Anomaly Detection

Loads the trained model and evaluates on a held-out test portion of telemetry
Computes reconstruction error per window and compares to the learned threshold
Shows summary metrics: precision, recall, F1 score, confusion matrix (TP, FP, TN, FN)
Tables of results with window IDs, true/predicted labels, and error values
Downloadable CSV of all scored windows

Page 4 — Evaluation

Interactive threshold slider to adjust the anomaly percentile dynamically
Real-time update of precision, recall, and F1 at the selected threshold
Confusion matrix visualization
Two chart columns:
Left: Reconstruction error timeline with threshold line and predicted-anomaly markers
Right: Overlaid histograms of error distribution for normal vs. anomalous windows
Threshold sensitivity search: scans 50 candidate percentiles and reports the best F1 score, with a data table of all (threshold, precision, recall, F1) combinations
Evaluation Metrics Detailed

All metrics are computed from the confusion matrix counts:

True Positives (TP): windows flagged as anomaly and truly anomalous
False Positives (FP): windows flagged as anomaly but actually normal
False Negatives (FN): windows not flagged but actually anomalous
True Negatives (TN): windows not flagged and truly normal

Derived metrics:

Precision = TP / (TP + FP) — proportion of flagged windows that are genuine anomalies
Recall = TP / (TP + FN) — proportion of actual anomalies that were flagged
F1 Score = 2 · (Precision · Recall) / (Precision + Recall) — harmonic mean, balances the two
Accuracy = (TP + TN) / total windows (reported contextually)

The dashboard additionally provides:

Threshold percentile: the percentage of training-window errors used as the cutoff (e.g., 95th percentile means only the top 5% of reconstruction errors are flagged)
Best-F1 threshold: the percentile that maximizes F1 across a fine grid (displayed in the Evaluation page)
Per-window reconstruction error: numeric value available in the results CSV for post-hoc analysis
Configuration (configs/config.yaml)

The YAML config centralizes all modifiable parameters. Key sections:

yaml
data:
  n_samples: 10000
  n_features: 5
  sensors: 
    - name: battery_voltage
      unit: V
    - name: motor_temperature
      unit: C
    - name: gyro_x
      unit: deg/s
    - name: gyro_y
      unit: deg/s
    - name: solar_current
      unit: A
  train_frac: 0.6
  random_seed: 42
window:
  seq_length: 50
  stride: 10
  n_anomalies: 8
model:
  latent_dim: 20
  lstm_units: 64
  dropout: 0.2
  learning_rate: 0.001
  epochs: 30
  batch_size: 32
anomaly:
  anomaly_frac: 0.08
  threshold_percentile: 95
Quick-Start Usage
bash
# 1. Clone the repository
git clone <repo-url>
cd spacecraft-anomaly-detection

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
# For Keras backend:
pip install tensorflow

# 4. Generate synthetic telemetry
python data/telemetry_generator.py

# 5. Launch the Streamlit dashboard
python -m streamlit run streamlit_app.py

# 6. Follow the four-page workflow:
#    – Generate data (Page 1)
#    – Train the model (Page 2)
#    – Score test windows (Page 3)
#    – Evaluate and tune threshold (Page 4)
File Reference
File	Purpose
configs/config.yaml	Project-wide parameters; re-read by every page
data/telemetry_generator.py	Synthetic data creation with anomaly injection
data/nasa_downloader.py	Stubs for real SMAP/Curiosity telemetry (URLs to be filled in)
models/lstm_autoencoder.py	NumPy and Keras autoencoder classes + factory
training/train.py	Training loop; threshold computation; artifact persistence
evaluation/evaluate.py (imported in dashboard)	Metric computation at fixed and optimal thresholds
evaluation/visualize.py (imported in dashboard)	Matplotlib plots for loss curve and error distributions
streamlit_app.py	Four-page web interface (data → train → detect → evaluate)
requirements.txt	numpy, pandas, matplotlib, pyyaml, streamlit; TensorFlow commented out
README.md	This documentation
DEPLOYMENT.md	Deployment checklist and troubleshooting tips
.gitignore	Standard Python / venv ignores
outputs/	Session-scoped artifacts (saved model, threshold, loss history)
Project History (Key Development Milestones)
Initial framework: LSTM autoencoder architecture selected for unsupervised reconstruction-based anomaly detection
Data pipeline: Synthetic generator with four anomaly types; sliding-window extraction at config‑specified seq_length and stride
Model dual implementation: NumPy backprop from scratch for educational transparency; Keras wrapper for production speed
Training fixes: Resolved KeyError on anomaly_frac; fixed Pandas loc/iloc mismatch; added dropout/learning‑rate/epochs/batch_size parameters to constructor signatures
Keras integration: Stripped learning_rate from model.fit() call; added keras_kwargs stripping of epochs/batch_size; ImportError guard with st.error + st.stop(); branched NumPy/keras training loops to avoid 'KerasLSTMAutoencoder' object has no attribute 'rng'
Dashboard redesign: Mission-control dark theme; custom-styled metrics cards; confusion matrix with color-coded cells; Plotly-based error timelines and distributions; interactive threshold slider; sensitivity search grid
Evaluation completeness: Added best-F1 threshold search; precision/recall/F1 display at operating threshold; downloadable results CSV; confusion matrix in both pages
Strengths & Limitations

Strengths

End‑to‑end pipeline from data generation through web-based evaluation
Two backend options accommodate different computational environments
Config-driven so parameters change without code edits
Professional web interface usable by non‑technical operations personnel
Transparent metrics: every number traces back to confusion-matrix counts

Limitations

Synthetic data only; real NASA telemetry integration requires filling URL stubs in nasa_downloader.py
LSTM autoencoder assumes anomalies manifest as increased reconstruction error; subtle temporal patterns may need additional feature engineering
Threshold fixed at training time; concept drift in on-orbit operations would require periodic re‑calibration
NumPy training is considerably slower than Keras; not recommended for large datasets or tight iteration cycles
Getting Real Data (Future Step)

The data/nasa_downloader.py file contains placeholder URLs for NASA SMAP satellite and Curiosity rover telemetry archives. To use real data:

Visit https://data.nasa.gov and search for "SMAP telemetry" or "Curiosity rover telemetry"
Locate the current API endpoint or CSV download link
Replace SMAP_TELEMETRY_URL and CURIOSITY_TELEMETRY_URL in nasa_downloader.py with the actual endpoints
Run download_smap_telemetry() or download_curiosity_telemetry() to fetch and standardize the data
The _standardize_columns() helper will rename NASA columns to the canonical names used throughout this project (battery_voltage, motor_temperature, gyro_x, gyro_y, solar_current)
Contact & Contribution

This project was developed as a complete implementation exercise covering data engineering, model development, and production-grade web deployment. Contributions—such as real-data integration, additional anomaly types, or alert-system extensions—are welcome via pull request.

This project demonstrates proficiency in deep learning for time‑series analysis, Python package modularity, Streamlit web‑application development, and end‑to‑end project delivery from concept to deployed interface.