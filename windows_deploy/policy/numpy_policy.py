"""Standalone deterministic policy evaluation."""
import numpy as np

DIMS = (54, 512, 256, 128, 8)
ROLES = ("turn_u", "yaw", "roll")


def array(data, key, shape):
    value = np.asarray(data[key], dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{key} must have shape {shape} and finite values")
    return value.copy()


class NumpyPolicy:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if "weight_0" in data:
                self.mean = array(data, "mean", (54,))
                self.std = array(data, "std", (54,))
                self.clip = np.asarray(data["clip"], dtype=np.float32)
                self.activation = "swish"  # Sprint 11 export_policies.py
                start, weight, bias = 0, "weight", "bias"
            else:
                self.mean = array(data, "obs_mean", (54,))
                self.std = array(data, "obs_std", (54,))
                clip = float(array(data, "obs_clip", ()))
                if clip <= 0:
                    raise ValueError("Expected a positive observation clip")
                self.clip = np.array([-clip, clip], dtype=np.float32)
                self.activation = data["activation"].item()
                start, weight, bias = (0 if "W_0" in data else 1), "W", "b"
            self.layers = tuple(
                (array(data, f"{weight}_{i}", (fan_in, fan_out)), array(data, f"{bias}_{i}", (fan_out,)))
                for i, (fan_in, fan_out) in enumerate(zip(DIMS, DIMS[1:]), start)
            )
        if (self.std <= 0).any() or self.clip.shape != (2,) or np.isnan(self.clip).any() or self.clip[0] > self.clip[1]:
            raise ValueError("Invalid observation normalization")
        if self.activation not in ("swish", "silu", "tanh"):
            raise ValueError("Unsupported activation")

    def act(self, obs_54):
        obs = np.asarray(obs_54, dtype=np.float32)
        if obs.shape != (54,) or not np.isfinite(obs).all():
            raise ValueError("Policy requires a finite float32 observation of shape (54,)")
        value = np.clip((obs - self.mean) / self.std, *self.clip)
        for weights, bias in self.layers[:-1]:
            value = value @ weights + bias
            if self.activation == "tanh":
                value = np.tanh(value)
            else:
                value = value / (1.0 + np.exp(-np.clip(value, -80, 80)))
        return np.tanh(value @ self.layers[-1][0] + self.layers[-1][1])

    __call__ = act


def write_dummy(path, seed=0):
    """Generate deterministic mock-only weights."""
    rng = np.random.default_rng(seed)
    params = dict(obs_mean=np.zeros(54, np.float32), obs_std=np.ones(54, np.float32),
                  obs_clip=np.float32(5), activation="swish")
    for i, (fan_in, fan_out) in enumerate(zip(DIMS, DIMS[1:])):
        params[f"W_{i}"] = (rng.standard_normal((fan_in, fan_out)) * 0.02).astype(np.float32)
        params[f"b_{i}"] = np.zeros(fan_out, np.float32)
    np.savez(path, **params)
