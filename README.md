# Spacecraft Anomaly Detection

An LSTM autoencoder that learns what normal spacecraft telemetry looks like and flags readings that do not match it.

[Live demo](https://spacecraft-anomaly-detection-duxrnbek2bcc5mmksjeeza.streamlit.app/)

## The problem

Spacecraft send more sensor readings than anyone can watch by hand, and labelled examples of real failures are rare. This project asks how well a model can spot faults when it is trained only on normal data.

The telemetry is simulated. It covers five sensors: battery voltage, motor temperature, two gyroscope axes and solar current.

## How it works

1. **Simulate** 50,000 readings and add faults to about 8% of the 50-reading windows.
2. **Scale** each sensor using fault-free readings from the training period.
3. **Train** the autoencoder on fault-free windows from the first 60% of the data.
4. **Set the alarm level** at the 95th percentile of the training reconstruction errors.
5. **Detect** on the remaining 40%. A window is flagged if its error is above the alarm level, or if a sensor repeats exactly the same value five or more times in a row.

| Fault | What the simulator does |
|---|---|
| Drift | Adds a steadily growing offset |
| Spike | Adds a sudden fixed offset |
| Dropout | Freezes a sensor at one value |
| Noise burst | Adds extra random noise |

## Results

Test period: 1,996 windows, 127 of them faulty. NumPy backend, default settings, one training run.

| Method | Faults caught | False alarms |
|---|---|---|
| Simple baseline and stuck-sensor rule | 116 | 101 |
| LSTM alone | 101 | 104 |
| LSTM and stuck-sensor rule | 127 | 104 |

The baseline scores each window by the mean squared value of its scaled readings.

![Distribution of reconstruction errors for normal and faulty windows](evaluation/plots/error_distribution.png)

### Limitations

- About 45% of alarms are false (104 of 231).
- The data is simulated. Fault sizes are the same for every sensor, so they are very large on quiet sensors such as the gyroscope and easy to detect there.
- The stuck-sensor rule matches how the simulator creates dropouts. Real sensors can repeat values during normal operation.
- The results come from one dataset and one random seed.
- The alarm level is fixed after training and would need recalibrating if normal behaviour changed.

## Run it

```bash
git clone https://github.com/vishwajeet-web12/spacecraft-anomaly-detection
cd spacecraft-anomaly-detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run streamlit_app.py
```

In the app, work through **Create data**, **Train**, **Detect** and **Evaluate**.

The same pipeline runs from the command line:

```bash
python data/telemetry_generator.py
python training/train.py
python training/anomaly_detector.py
python evaluation/evaluate.py
python evaluation/visualize.py
```

Training and detection overwrite the saved data, weights and results in the repository.

## Project layout

```
streamlit_app.py   Web app
configs/           Settings and the saved alarm level
data/              Telemetry simulator and generated data
models/            LSTM autoencoder and saved weights
training/          Training and detection scripts
evaluation/        Metrics and plots
tests/             Pipeline tests
```

Settings such as the number of readings, window length and training rounds are in `configs/config.yaml`.

## Model

The default backend is an LSTM autoencoder written in NumPy, including backpropagation through time and the Adam optimiser. A TensorFlow/Keras backend is also included, but the results above do not use it and it has not been tested with the current pipeline.

## Next steps

- Test on real spacecraft telemetry.
- Reduce false alarms.
- Repeat the comparison across several simulated datasets.

## Author

[Vishwajeet](https://github.com/vishwajeet-web12)
