from time import perf_counter
import numpy as np
import pytest
from policy.numpy_policy import NumpyPolicy, write_dummy


def test_policy(tmp_path):
    path = tmp_path / "dummy.npz"
    write_dummy(path)
    policy = NumpyPolicy(path)
    obs = np.ones(54, np.float32)
    expected = obs.copy()
    for weights, bias in policy.layers[:-1]:
        raw = expected @ weights + bias
        expected = raw / (1 + np.exp(-raw))
    expected = np.tanh(expected @ policy.layers[-1][0] + policy.layers[-1][1])
    action = policy.act(obs)
    assert action.shape == (8,) and action.dtype == np.float32
    assert np.max(np.abs(action)) <= 1
    np.testing.assert_allclose(action, expected)
    with pytest.raises(ValueError):
        policy.act(np.zeros(53))
    began = perf_counter()
    for _ in range(1000):
        policy.act(obs)
    mean_ms = perf_counter() - began
    print(f"Actor mean {mean_ms:.4f} ms")
    assert mean_ms < 0.5
