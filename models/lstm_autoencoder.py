"""
LSTM Autoencoder for spacecraft anomaly detection.

Two implementations:

1. NumPyLSTMAutoencoder — runs without TensorFlow.
2. KerasLSTMAutoencoder — requires TensorFlow (faster training).

Both share the same interface: fit(), reconstruction_error(), save_weights(), load_weights().
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np


@dataclass
class ModelConfig:
    seq_length: int = 50
    n_features: int = 5
    latent_dim: int = 16
    lstm_units: int = 64
    dropout: float = 0.1
    learning_rate: float = 0.001
    epochs: int = 30
    batch_size: int = 128

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @staticmethod
    def load(path: str) -> "ModelConfig":
        with open(path, "r") as f:
            return ModelConfig(**json.load(f))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def dsigmoid(y: np.ndarray) -> np.ndarray:
    return y * (1.0 - y)


def dtanh(y: np.ndarray) -> np.ndarray:
    return 1.0 - y ** 2


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


class LSTMCell:
    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        scale = 1.0 / np.sqrt(input_dim + hidden_dim)
        self.W = rng.normal(0.0, scale, size=(4 * hidden_dim, input_dim + hidden_dim))
        self.b = np.zeros(4 * hidden_dim)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x_t, h_prev, c_prev):
        concat = np.concatenate([x_t, h_prev], axis=0)
        gates = self.W @ concat + self.b
        h_dim = self.hidden_dim
        f = sigmoid(gates[0:h_dim])
        i = sigmoid(gates[h_dim:2 * h_dim])
        g = np.tanh(gates[2 * h_dim:3 * h_dim])
        o = sigmoid(gates[3 * h_dim:4 * h_dim])
        c_t = f * c_prev + i * g
        h_t = o * np.tanh(c_t)
        cache = {
            "concat": concat, "gates": gates,
            "f": f, "i": i, "g": g, "o": o,
            "c_t": c_t, "c_prev": c_prev,
            "tanh_c": np.tanh(c_t),
        }
        return h_t, c_t, cache

    def backward(self, dh_next, dc_next, cache):
        h_dim = self.hidden_dim
        f = cache["f"]; i = cache["i"]; g = cache["g"]; o = cache["o"]
        c_t = cache["c_t"]; c_prev = cache["c_prev"]
        tanh_c = cache["tanh_c"]
        concat = cache["concat"]

        do = dh_next * tanh_c * dsigmoid(o)
        dc = dc_next + dh_next * o * dtanh(tanh_c)
        di = dc * g * dsigmoid(i)
        dg = dc * i * dtanh(g)
        df = dc * c_prev * dsigmoid(f)

        dgates = np.concatenate([df, di, dg, do])
        self.dW += np.outer(dgates, concat)
        self.db += dgates

        dconcat = self.W.T @ dgates
        dx_t = dconcat[: self.input_dim]
        dh_prev = dconcat[self.input_dim:]
        dc_prev = dc * f
        return dx_t, dh_prev, dc_prev


class LSTMRecurrent:
    def __init__(self, input_dim, hidden_dim, rng, return_sequences=False):
        self.cell = LSTMCell(input_dim, hidden_dim, rng)
        self.return_sequences = return_sequences

    def forward(self, x):
        seq_len, input_dim = x.shape
        hidden_dim = self.cell.hidden_dim
        h = np.zeros(hidden_dim)
        c = np.zeros(hidden_dim)
        hidden_states = np.zeros((seq_len, hidden_dim))
        caches = []
        for t in range(seq_len):
            h, c, cache = self.cell.forward(x[t], h, c)
            hidden_states[t] = h
            caches.append(cache)
        if self.return_sequences:
            return hidden_states, h, c, caches
        return h, c, caches

    def backward(self, dhidden, dc_final, caches, x):
        seq_len = x.shape[0]
        input_dim = x.shape[1]
        hidden_dim = self.cell.hidden_dim
        dx = np.zeros((seq_len, input_dim))
        dc = dc_final.copy()

        if self.return_sequences:
            dh = np.zeros(hidden_dim)
            for t in reversed(range(seq_len)):
                total_dh = dhidden[t] + dh
                cache = caches[t]
                dx_t, dh, dc = self.cell.backward(total_dh, dc, cache)
                dx[t] = dx_t
        else:
            dh = dhidden.copy()
            for t in reversed(range(seq_len)):
                cache = caches[t]
                dx_t, dh, dc = self.cell.backward(dh, dc, cache)
                dx[t] = dx_t

        return dx


class Dense:
    def __init__(self, input_dim, output_dim, rng, activation="linear"):
        scale = 1.0 / np.sqrt(input_dim)
        self.W = rng.normal(0.0, scale, size=(input_dim, output_dim))
        self.b = np.zeros(output_dim)
        self.activation = activation
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.cache = None
        self.was_1d = False

    def forward(self, x):
        x = np.asarray(x)
        self.was_1d = x.ndim == 1
        if self.was_1d:
            x = x.reshape(1, -1)
        self.cache = x
        z = x @ self.W + self.b
        if self.activation == "tanh":
            result = np.tanh(z)
        elif self.activation == "sigmoid":
            result = sigmoid(z)
        else:
            result = z
        return result.reshape(-1) if self.was_1d else result

    def backward(self, dout):
        dout = np.asarray(dout)
        if dout.ndim == 1:
            dout = dout.reshape(1, -1)
        x = self.cache
        if self.activation == "tanh":
            z = x @ self.W + self.b
            dout = dout * dtanh(np.tanh(z))
        elif self.activation == "sigmoid":
            z = x @ self.W + self.b
            dout = dout * dsigmoid(sigmoid(z))
        self.dW += x.T @ dout
        self.db += dout.sum(axis=0)
        dx = dout @ self.W.T
        return dx.reshape(-1) if self.was_1d else dx


class NumPyLSTMAutoencoder:
    def __init__(self, seq_length, n_features, latent_dim=16,
                 lstm_units=64, dropout=0.1, learning_rate=0.001,
                 epochs=30, batch_size=128, seed=42):
        self.seq_length = seq_length
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

        self.encoder = LSTMRecurrent(n_features, lstm_units, self.rng,
                                     return_sequences=False)
        self.latent_to_h = Dense(lstm_units, lstm_units, self.rng, activation="tanh")
        self.latent_to_c = Dense(lstm_units, lstm_units, self.rng, activation="tanh")

        self.decoder = LSTMRecurrent(lstm_units, lstm_units, self.rng,
                                     return_sequences=True)
        self.output_dense = Dense(lstm_units, n_features, self.rng,
                                  activation="linear")

        self.history = {"loss": []}
        self._adam = None
        self._steps = 0

    def forward(self, x):
        latent, c_final, enc_caches = self.encoder.forward(x)
        h0 = self.latent_to_h.forward(latent)
        c0 = self.latent_to_c.forward(latent)

        seq_len = self.seq_length
        hidden_dim = self.lstm_units
        decoder_inputs = np.tile(h0, (seq_len, 1))
        hidden_seq, h_final, c_final, dec_caches = self.decoder.forward(
            decoder_inputs)

        outputs = np.zeros((seq_len, self.n_features))
        for t in range(seq_len):
            outputs[t] = self.output_dense.forward(hidden_seq[t])

        cache = {
            "latent": latent, "h0": h0, "c0": c0,
            "enc_caches": enc_caches,
            "hidden_seq": hidden_seq, "dec_caches": dec_caches,
        }
        return outputs, cache

    def _apply_gradients(self, batch_len, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        """One Adam update from the gradients summed over a batch."""
        parts = [self.encoder.cell, self.latent_to_h, self.latent_to_c,
                 self.decoder.cell, self.output_dense]
        params = [(c, name) for c in parts for name in ("W", "b")]
        if self._adam is None:
            self._adam = [[np.zeros_like(getattr(c, n)), np.zeros_like(getattr(c, n))]
                          for c, n in params]
        self._steps += 1
        for (comp, name), moments in zip(params, self._adam):
            grad = getattr(comp, "d" + name) / batch_len
            moments[0] = beta1 * moments[0] + (1 - beta1) * grad
            moments[1] = beta2 * moments[1] + (1 - beta2) * grad ** 2
            mean = moments[0] / (1 - beta1 ** self._steps)
            var = moments[1] / (1 - beta2 ** self._steps)
            setattr(comp, name, getattr(comp, name) - lr * mean / (np.sqrt(var) + eps))

    def reconstruction_error(self, X):
        n = X.shape[0]
        errors = np.zeros(n)
        for i in range(n):
            recon, _ = self.forward(X[i])
            errors[i] = mse(X[i], recon)
        return errors

    def _zero_grads(self):
        for comp in [self.encoder.cell, self.latent_to_h, self.latent_to_c,
                     self.decoder.cell, self.output_dense]:
            comp.dW.fill(0.0)
            comp.db.fill(0.0)

    def _accumulate_gradients(self, x, target, recon, cache):
        seq_len = self.seq_length
        n_features = self.n_features
        hidden_dim = self.lstm_units

        dhidden_seq = np.zeros_like(cache["hidden_seq"])
        for t in range(seq_len):
            dout = 2.0 * (recon[t] - target[t]) / (seq_len * n_features)
            # The layer only remembers its last input, so restore step t's.
            self.output_dense.cache = cache["hidden_seq"][t : t + 1]
            dx_t = self.output_dense.backward(dout)
            dhidden_seq[t] = dx_t

        d_hidden_final = np.zeros(hidden_dim)
        d_c_final = np.zeros(hidden_dim)
        decoder_dx = self.decoder.backward(dhidden_seq, d_c_final,
                                           cache["dec_caches"],
                                           np.tile(cache["h0"], (seq_len, 1)))

        dh0_from_decoder = np.sum(decoder_dx, axis=0)
        dh0_total = dh0_from_decoder
        dlatent_from_h = self.latent_to_h.backward(dh0_total)
        dc0_total = d_c_final
        dlatent_from_c = self.latent_to_c.backward(dc0_total)
        dlatent = dlatent_from_h + dlatent_from_c

        self.encoder.backward(dlatent, np.zeros(hidden_dim),
                              cache["enc_caches"], x)

    def fit(self, X, epochs=30, batch_size=128,
            learning_rate=0.001, verbose=1):
        n = X.shape[0]
        lr = learning_rate

        for epoch in range(epochs):
            perm = self.rng.permutation(n)
            epoch_loss = 0.0

            for start in range(0, n, batch_size):
                batch_idx = perm[start:start + batch_size]
                self._zero_grads()
                batch_loss = 0.0
                for i in batch_idx:
                    recon, cache = self.forward(X[i])
                    batch_loss += mse(X[i], recon)
                    self._accumulate_gradients(X[i], X[i], recon, cache)
                batch_loss /= len(batch_idx)
                epoch_loss += batch_loss * len(batch_idx)

                self._apply_gradients(len(batch_idx), lr)

            epoch_loss /= n
            self.history["loss"].append(epoch_loss)

            if verbose and (epoch % max(1, epochs // 5) == 0 or epoch == epochs - 1):
                print(f"  Epoch {epoch + 1}/{epochs} - loss: {epoch_loss:.6f}")

        return self

    def save_weights(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        weights = {
            "encoder_W": self.encoder.cell.W, "encoder_b": self.encoder.cell.b,
            "latent_to_h_W": self.latent_to_h.W, "latent_to_h_b": self.latent_to_h.b,
            "latent_to_c_W": self.latent_to_c.W, "latent_to_c_b": self.latent_to_c.b,
            "decoder_W": self.decoder.cell.W, "decoder_b": self.decoder.cell.b,
            "output_W": self.output_dense.W, "output_b": self.output_dense.b,
        }
        np.savez(path, **weights)

    def load_weights(self, path):
        z = np.load(path)
        self.encoder.cell.W = z["encoder_W"]
        self.encoder.cell.b = z["encoder_b"]
        self.latent_to_h.W = z["latent_to_h_W"]
        self.latent_to_h.b = z["latent_to_h_b"]
        self.latent_to_c.W = z["latent_to_c_W"]
        self.latent_to_c.b = z["latent_to_c_b"]
        self.decoder.cell.W = z["decoder_W"]
        self.decoder.cell.b = z["decoder_b"]
        self.output_dense.W = z["output_W"]
        self.output_dense.b = z["output_b"]
        return self


class KerasLSTMAutoencoder:
    def __init__(self, seq_length, n_features, latent_dim=16,
                 lstm_units=64, dropout=0.1, learning_rate=0.001,
                 epochs=30, batch_size=128):
        try:
            import tensorflow as tf
            from tensorflow import keras
        except ImportError as exc:
            raise ImportError(
                "TensorFlow is required for KerasLSTMAutoencoder. "
                "Install it with `pip install tensorflow`, or use "
                "NumPyLSTMAutoencoder instead which runs without TF."
            ) from exc

        self.seq_length = seq_length
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = self._build_model()
        self.history = None

    def _build_model(self):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers

        inputs = keras.Input(shape=(self.seq_length, self.n_features))
        encoded = layers.LSTM(self.lstm_units, return_sequences=False,
                              dropout=self.dropout)(inputs)
        latent = layers.Dense(self.latent_dim, activation="relu")(encoded)
        repeated = layers.RepeatVector(self.seq_length)(latent)
        decoded = layers.LSTM(self.lstm_units, return_sequences=True,
                              dropout=self.dropout)(repeated)
        outputs = layers.TimeDistributed(
            layers.Dense(self.n_features))(decoded)

        autoencoder = keras.Model(inputs, outputs)
        autoencoder.compile(optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
                            loss="mse")
        return autoencoder

    def fit(self, X, epochs=None, batch_size=None, verbose=1, validation_data=None, **kwargs):
        epochs = epochs or self.epochs
        batch_size = batch_size or self.batch_size
        kwargs_dict = dict(epochs=epochs, batch_size=batch_size, verbose=verbose)
        if validation_data is not None:
            kwargs_dict["validation_data"] = validation_data
        self.history = self.model.fit(X, X, **kwargs_dict)
        return self

    def reconstruction_error(self, X):
        reconstructions = self.model.predict(X, verbose=0)
        return np.mean((X - reconstructions) ** 2, axis=(1, 2))

    def _keras_path(self, path):
        """Ensure Keras weight path ends with .weights.h5."""
        if not path.endswith(".weights.h5"):
            if "." in path:
                path = path.rsplit(".", 1)[0] + ".weights.h5"
            else:
                path = path + ".weights.h5"
        return path

    def save_weights(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        path = self._keras_path(path)
        self.model.save_weights(path)
        return path

    def load_weights(self, path):
        path = self._keras_path(path)
        self.model.load_weights(path)
        return self


def LSTMAutoencoder(use_keras=False, **kwargs):
    if use_keras:
        return KerasLSTMAutoencoder(**kwargs)
    return NumPyLSTMAutoencoder(**kwargs)


__all__ = [
    "ModelConfig",
    "NumPyLSTMAutoencoder",
    "KerasLSTMAutoencoder",
    "LSTMAutoencoder",
]