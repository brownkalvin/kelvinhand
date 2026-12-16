"""Deterministic zero-camera inference for exported KelvinHand PPO actors."""

from pathlib import Path

import numpy as np


class NumpyPolicy:
    """Load a 54-input actor and return its eight bounded motor increments."""

    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as data:
            self.mean = data["mean"]
            self.std = data["std"]
            self.clip = data["clip"]
            self.layers = [(data[f"weight_{i}"], data[f"bias_{i}"]) for i in range(4)]
        if self.mean.shape != (54,) or self.std.shape != (54,) or self.clip.shape != (2,):
            raise ValueError("Expected a 54-feature observation normalizer")
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.std) & (self.std > 0)):
            raise ValueError("Invalid observation normalizer")
        if np.isnan(self.clip).any() or self.clip[0] > self.clip[1]:
            raise ValueError("Invalid observation clipping bounds")
        dimensions = (54, 512, 256, 128, 8)
        for index, (weight, bias) in enumerate(self.layers):
            if weight.shape != dimensions[index:index + 2] or bias.shape != (dimensions[index + 1],):
                raise ValueError(f"Invalid dimensions for actor layer {index}")
            if not np.isfinite(weight).all() or not np.isfinite(bias).all():
                raise ValueError(f"Nonfinite parameters in actor layer {index}")

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        x = np.asarray(observation, dtype=np.float32)
        if x.ndim == 0 or x.shape[-1] != 54:
            raise ValueError("Expected 54 features on the last observation axis")
        x = np.clip((x - self.mean) / self.std, *self.clip)
        for weight, bias in self.layers[:-1]:
            x = x @ weight + bias
            x = x / (1.0 + np.exp(np.clip(-x, -80.0, 80.0)))
        weight, bias = self.layers[-1]
        return np.tanh(x @ weight + bias)
