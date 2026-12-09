<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Spacecraft Anomaly Detection - README</title>
  <style>
    :root {
      color-scheme: light;
    }
    body {
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      max-width: 800px;
      margin: 0 auto;
      padding: 20px;
      background: #f8f9fa;
      color: #212529;
    }
    .top-actions {
      background: white;
      padding: 20px;
      border-radius: 8px;
      margin-bottom: 24px;
      border: 1px solid #e3e6e8;
      box-shadow: 0 1px 2px rgba(0,0,0,0.05);
    }
    .copy-btn {
      background: #0d6efd;
      color: white;
      border: none;
      padding: 8px 16px;
      font-size: 14px;
      font-weight: 500;
      border-radius: 4px;
      cursor: pointer;
      transition: background 0.2s;
      float: right;
    }
    .copy-btn:hover {
      background: #0b5ed7;
    }
    .copy-btn:focus {
      outline: 2px solid #0d6efd;
      outline-offset: 2px;
    }
    .copy-btn.copied {
      background: #198754;
    }
    .copy-btn.copied:hover {
      background: #18a558;
    }
    .copy-toast {
      position: fixed;
      bottom: 20px;
      right: 20px;
      background: #198754;
      color: white;
      padding: 8px 16px;
      border-radius: 4px;
      font-size: 14px;
      display: none;
      z-index: 1000;
    }
    .content {
      line-height: 1.6;
    }
    .content h1, .content h2, .content h3 {
      color: #343a40;
      margin-top: 24px;
      margin-bottom: 12px;
    }
    .content p {
      margin-bottom: 16px;
    }
    .content code {
      background: #e9ecef;
      padding: 2px 6px;
      border-radius: 3px;
      font-size: 85%;
    }
    .content pre {
      background: #e9ecef;
      padding: 16px;
      border-radius: 6px;
      overflow-x: auto;
      margin: 16px 0;
    }
    .content pre code {
      background: transparent;
      padding: 0;
    }
    .content .yaml {
      background: #f8f9fa;
      padding: 16px;
      border-radius: 6px;
      overflow-x: auto;
      border: 1px solid #e3e6e8;
      margin: 16px 0;
    }
  </style>
</head>
<body>
  <div class="top-actions">
    <button class="copy-btn" id="copyBtn" onclick="copyToClipboard()">Copy to Clipboard</button>
  </div>

  <div class="content" id="readmeContent">
    <h1>Spacecraft Anomaly Detection Project</h1>

<h2>Project Summary</h2>

<p>This project delivers a complete, end-to-end system for unsupervised anomaly detection on spacecraft telemetry data. The core capability uses an LSTM autoencoder trained exclusively on nominal (normal) sensor windows; anomalous windows produce significantly higher reconstruction error, enabling automated flagging for ground-based review.</p>

<p>The implementation spans four interconnected components: synthetic data generation with physically-motivated anomaly types, model training using both TensorFlow/Keras and pure-Numpy backpropagation, real-time anomaly scoring via a web interface, and comprehensive evaluation with threshold tuning and performance visualization.</p>

<h2>Problem Addressed</h2>

<p>Spacecraft operations generate continuous telemetry streams from diverse sensors—battery voltage, motor temperature, gyroscope axes, solar current. Detecting deviations from normal operation is critical for mission safety, but labeled anomaly data is rarely available on orbit. This project demonstrates a practical approach: train on normal-only data, score held-out windows, and surface candidates for operator review.</p>

<h2>What Was Implemented</h2>

<h3>Data Generation Module</h3>

<p>Creates synthetic telemetry datasets with four injected anomaly types:</p>

<ul>
<li><strong>Sensor drift</strong>: Gradual voltage shift over a window of timesteps</li>
<li><strong>Spike</strong>: Transient voltage surge lasting several steps</li>
<li><strong>Dropout</strong>: Complete loss of one sensor channel for a subset of steps</li>
<li><strong>Noise burst</strong>: Added Gaussian white noise exceeding normal variance</li>
</ul>

<p>The generator produces two CSV files:</p>

<ul>
<li><strong>telemetry.csv</strong> — raw time-series data with timestamps and five sensor channels</li>
<li><strong>anomaly_labels.csv</strong> — window-level labels identifying anomaly type or normal operation</li>
</ul>

<p>Key parameters controllable via <code>configs/config.yaml</code>:</p>

<ul>
<li>Total timesteps and anomaly fraction</li>
<li>Window length (<code>seq_length</code>) and stride for sliding-window extraction</li>
<li>Sensor definitions with names and units</li>
<li>Random seed for reproducibility</li>
</ul>

<h3>Model Architecture</h3>

<p>Two complementary implementations:</p>

<h4>NumPy version</h4>

<p>Pure Python/Numpy backpropagation-through-time. Includes custom <code>LSTMCell</code>, <code>LSTMRecurrent</code>, and <code>Dense</code> classes with gradient updates manually applied. Accepts <code>epochs</code>, <code>batch_size</code>, and <code>learning_rate</code> in the constructor. Useful for environments where TensorFlow is unavailable or for educational study of the learning dynamics.</p>

<h4>TensorFlow/Keras version</h4>

<p>Wrapper around <code>tf.keras.layers.LSTM</code> and <code>tf.keras.Model</code>. Compiles with mean-squared-error loss and the Adam optimizer. Training uses <code>model.fit()</code>. The constructor does <strong>not</strong> accept <code>epochs</code> or <code>batch_size</code>; those are passed to <code>fit()</code>. Requires <code>tensorflow</code> to be installed.</p>

<p>Both implementations expose a consistent API:</p>

<ul>
<li><code>forward(x)</code> — returns reconstructed output and cache for gradient accumulation</li>
<li><code>reconstruction_error(x)</code> — per-window MSE between input and reconstruction</li>
<li><code>fit(x, **kwargs)</code> — training method (backend-dependent)</li>
<li><code>save_weights(path)</code> / <code>load_weights(path)</code> — persistence</li>
<li><code>history</code> attribute — training loss curve</li>
</ul>

<p>A factory function <code>LSTMAutoencoder(config, use_keras=True/False)</code> selects the backend at instantiation time.</p>

<h3>Training Script</h3>

<p>Orchestrates the training workflow:</p>

<ol>
<li>Loads config and generates windowed data from full telemetry</li>
<li>Filters to normal-only windows for training (anomalous windows excluded)</li>
<li>Instantiates the model (Keras or NumPy as configured)</li>
<li>Trains and computes reconstruction-error threshold from the 95th percentile of training-window errors</li>
<li>Persists model weights, config, and threshold to disk</li>
</ol>

<h3>Streamlit Dashboard</h3>

<p>A four-page professional application with mission-control aesthetic styling (dark theme, custom metrics, color-coded confusion matrix, Plotly charts). The page flow is:</p>

<h4>Page 1 — Data Generation</h4>

<p>Sliders and inputs for sample count, anomaly fraction, window size, stride, and random seed. Button to generate telemetry; preview of generated sensor data and line plots per channel. Saves <code>data/telemetry.csv</code> and <code>data/anomaly_labels.csv</code> into session state.</p>

<h4>Page 2 — Model Training</h4>

<p>Hyperparameter controls: latent dimension, LSTM units, dropout, learning rate, epochs, batch size. Checkbox to select Keras (TensorFlow) or NumPy backend. Train button initiates training with a progress bar; displays loss curve per epoch. Threshold percentile selector (default 95). On completion, stores model, config, and threshold in session state; downloads artifacts.</p>

<h4>Page 3 — Anomaly Detection</h4>

<p>Loads the trained model and evaluates on a held-out test portion of telemetry. Computes reconstruction error per window and compares to the learned threshold. Shows summary metrics: precision, recall, F1 score, confusion matrix (TP, FP, TN, FN). Tables of results with window IDs, true/predicted labels, and error values. Downloadable CSV of all scored windows.</p>

<h4>Page 4 — Evaluation</h4>

<p>Interactive threshold slider to adjust the anomaly percentile dynamically. Real-time update of precision, recall, and F1 at the selected threshold. Confusion matrix visualization. Two chart columns:</p>

<ul>
<li><strong>Left:</strong> Reconstruction error timeline with threshold line and predicted-anomaly markers</li>
<li><strong>Right:</strong> Overlaid histograms of error distribution for normal vs. anomalous windows</li>
</ul>

<p>Threshold sensitivity search: scans 50 candidate percentiles and reports the best F1 score, with a data table of all (threshold, precision, recall, F1) combinations.</p>

<h2>Evaluation Metrics Detailed</h2>

<p>All metrics are computed from the confusion matrix counts:</p>

<ul>
<li><strong>True Positives (TP)</strong>: windows flagged as anomaly and truly anomalous</li>
<li><strong>False Positives (FP)</strong>: windows flagged as anomaly but actually normal</li>
<li><strong>False Negatives (FN)</strong>: windows not flagged but actually anomalous</li>
<li><strong>True Negatives (TN)</strong>: windows not flagged and truly normal</li>
</ul>

<p>Derived metrics:</p>

<ul>
<li><strong>Precision</strong> = TP / (TP + FP) — proportion of flagged windows that are genuine anomalies</li>
<li><strong>Recall</strong> = TP / (TP + FN) — proportion of actual anomalies that were flagged</li>
<li><strong>F1 Score</strong> = 2 · (Precision · Recall) / (Precision + Recall) — harmonic mean, balances the two</li>
<li><strong>Accuracy</strong> = (TP + TN) / total windows (reported contextually)</li>
</ul>

<p>The dashboard additionally provides:</p>

<ul>
<li><strong>Threshold percentile</strong>: the percentage of training-window errors used as the cutoff (e.g., 95th percentile means only the top 5% of reconstruction errors are flagged)</li>
<li><strong>Best-F1 threshold</strong>: the percentile that maximizes F1 across a fine grid (displayed in the Evaluation page)</li>
<li><strong>Per-window reconstruction error</strong>: numeric value available in the results CSV for post-hoc analysis</li>
</ul>

<h2>Configuration</h2>

<p>The YAML config centralizes all modifiable parameters. Key sections:</p>

<pre><code class="yaml">data:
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
  threshold_percentile: 95</code></pre>

<h2>Quick-Start Usage</h2>

<pre><code>bash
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
python -m streamlit run streamlit_app.py  # opens browser
# Or: python data/telemetry_generator.py --config configs/config.yaml

# 5. Train model via Streamlit → "2. Model Training" page
# Or: python training/train.py

# 6. Run anomaly detection → "3. Anomaly Detection" page
# 7. Review results → "4. Evaluation" page
</code></pre>

<h2>Project History (Key Development Milestones)</h2>

<ul>
<li><strong>Initial framework</strong>: LSTM autoencoder architecture selected for unsupervised reconstruction-based anomaly detection</li>
<li><strong>Data pipeline</strong>: Synthetic generator with four anomaly types; sliding-window extraction at config‑specified seq_length and stride</li>
<li><strong>Model dual implementation</strong>: NumPy backprop from scratch for educational transparency; Keras wrapper for production speed</li>
<li><strong>Training fixes</strong>: Resolved KeyError on <code>anomaly_frac</code>; fixed Pandas <code>loc</code>/<code>iloc</code> mismatch; added dropout/learning‑rate/epochs/batch_size parameters to constructor signatures</li>
<li><strong>Keras integration</strong>: Stripped <code>learning_rate</code> from <code>model.fit()</code> call; added <code>keras_kwargs</code> stripping of <code>epochs</code>/<code>batch_size</code>; ImportError guard with <code>st.error</code> + <code>st.stop()</code>; branched NumPy/keras training loops to avoid <code>'KerasLSTMAutoencoder' object has no attribute 'rng'</code></li>
<li><strong>Dashboard redesign</strong>: Mission-control dark theme; custom-styled metrics cards; confusion matrix with color-coded cells; Plotly‑based error timelines and distributions; interactive threshold slider; sensitivity search grid</li>
<li><strong>Evaluation completeness</strong>: Added best-F1 threshold search; precision/recall/F1 display at operating threshold; downloadable results CSV; confusion matrix in both pages</li>
</ul>

<h2>Strengths &amp; Limitations</h2>

<h3>Strengths</h3>

<ul>
<li>End‑to‑end pipeline from data generation through web‑based evaluation</li>
<li>Two backend options accommodate different computational environments</li>
<li>Config‑driven so parameters change without code edits</li>
<li>Professional web interface usable by non‑technical operations personnel</li>
<li>Transparent metrics: every number traces back to confusion‑matrix counts</li>
</ul>

<h3>Limitations</h3>

<ul>
<li>Synthetic data only; real NASA telemetry integration requires filling URL stubs in <code>nasa_downloader.py</code></li>
<li>LSTM autoencoder assumes anomalies manifest as increased reconstruction error; subtle temporal patterns may need additional feature engineering</li>
<li>Threshold fixed at training time; concept drift in on-orbit operations would require periodic re‑calibration</li>
<li>NumPy training is considerably slower than Keras; not recommended for large datasets or tight iteration cycles</li>
</ul>

<h2>Getting Real Data (Future Step)</h2>

<p>The <code>data/nasa_downloader.py</code> file contains placeholder URLs for NASA SMAP satellite and Curiosity rover telemetry archives. To use real data:</p>

<ol>
<li>Visit <a href="https://data.nasa.gov">https://data.nasa.gov</a> and search for "SMAP telemetry" or "Curiosity rover telemetry"</li>
<li>Locate the current API endpoint or CSV download link</li>
<li>Replace <code>SMAP_TELEMETRY_URL</code> and <code>CURIOSITY_TELEMETRY_URL</code> in <code>nasa_downloader.py</code> with the actual endpoints</li>
<li>Run <code>download_smap_telemetry()</code> or <code>download_curiosity_telemetry()</code> to fetch and standardize the data</li>
<li>The <code>_standardize_columns()</code> helper will rename NASA columns to the canonical names used throughout this project (battery_voltage, motor_temperature, gyro_x, gyro_y, solar_current)</li>
</ol>

<h2>Contact &amp; Contribution</h2>

<p>This project was developed as a complete implementation exercise covering data engineering, model development, and production‑grade web deployment. Contributions—such as real-data integration, additional anomaly types, or alert-system extensions—are welcome via pull request.</p>

<p>This project demonstrates proficiency in deep learning for time‑series analysis, Python package modularity, Streamlit web‑application development, and end‑to‑end project delivery from concept to deployed interface.</p>

<h2>Git Commands (Quick Reference)</h2>

<pre><code>bash
git init
git add .
git commit -m "initial: Spacecraft Anomaly Detection project"
git remote add origin https://github.com/your-username/spacecraft-anomaly-detection.git
git branch -M main
git push -u origin main
</code></pre>

<hr>

<p>Built with ❤️ for spacecraft health monitoring — demonstrating proficiency in deep learning, time‑series analysis, and production‑ready Python deployment.</p>
  </div>

  <div class="copy-toast" id="copyToast">Copied to clipboard!</div>

  <script>
    function copyToClipboard() {
      const text = document.getElementById('readmeContent').innerText;
      navigator.clipboard.writeText(text).then(() => {
        showToast();
      });
    }

    function showToast() {
      const toast = document.getElementById('copyToast');
      toast.style.display = 'block';
      setTimeout(() => {
        toast.style.display = 'none';
      }, 2000);
    }

    // Copy button state management
    const copyBtn = document.getElementById('copyBtn');
    const originalText = copyBtn.textContent;

    // Highlight on copy
    copyBtn.addEventListener('click', function() {
      this.textContent = 'Copied!';
      this.classList.add('copied');
      setTimeout(() => {
        this.textContent = originalText;
        this.classList.remove('copied');
      }, 2000);
    });
  </script>
</body>
</html>
