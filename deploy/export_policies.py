"""Export deterministic Brax actors and validate CPU parity and latency."""

import argparse
import json
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np
from brax.training.agents.ppo import checkpoint as brax_checkpoint
from brax.training.agents.ppo import networks
from brax.training.acme import running_statistics

try:
    from .numpy_policy import NumpyPolicy
except ImportError:
    from numpy_policy import NumpyPolicy


LEGACY_ROLES = ("yaw_pos", "yaw_neg", "roll", "turn_u")
SPRINT6_ROLES = ("yaw", "roll", "turn_u_pos", "turn_u_neg")
SPRINT7_ROLES = ("yaw", "roll", "turn_u")
ROLES = tuple(dict.fromkeys((*LEGACY_ROLES, *SPRINT6_ROLES)))


def extract(checkpoint):
    config = json.loads((checkpoint / "ppo_network_config.json").read_text())
    network = config["network_factory_kwargs"]
    if (config["action_size"] != 8 or config["observation_size"]["state"]["shape"] != [54]
            or network["distribution_type"] != "tanh_normal" or network["activation"] != "silu"
            or network["policy_hidden_layer_sizes"] != [512, 256, 128]
            or network["policy_obs_key"] != "state"):
        raise ValueError(f"Unsupported actor architecture in {checkpoint}")
    state, actor, *_ = brax_checkpoint.load(str(checkpoint))
    mean = state.mean["state"] if config["normalize_observations"] else np.zeros(54)
    std = state.std["state"] if config["normalize_observations"] else np.ones(54)
    # The current Brax policy uses normalization with max_abs_value=None.
    arrays = {"mean": mean, "std": std, "clip": [-np.inf, np.inf]}
    layers = actor["params"]
    for index in range(4):
        dense = layers[f"hidden_{index}"]
        weight, bias = dense["kernel"], dense["bias"]
        if index == 3:
            if weight.shape[-1] != 16 or bias.shape != (16,):
                raise ValueError("Expected separate eight-dimensional mean and scale logits")
            weight, bias = weight[:, :8], bias[:8]
        arrays[f"weight_{index}"], arrays[f"bias_{index}"] = weight, bias
    return {name: np.asarray(value, dtype=np.float32) for name, value in arrays.items()}


def verify(checkpoint, exported):
    policy = NumpyPolicy(exported)
    observations = np.random.default_rng(74).standard_normal((100, 54), dtype=np.float32)
    config = json.loads((checkpoint / "ppo_network_config.json").read_text())
    params = brax_checkpoint.load(str(checkpoint))
    preprocess = running_statistics.normalize if config["normalize_observations"] else (
        lambda obs, _: obs)
    architecture = networks.make_ppo_networks(
        observation_size={key: tuple(value["shape"]) for key, value in config["observation_size"].items()},
        action_size=8, preprocess_observations_fn=preprocess,
        policy_hidden_layer_sizes=(512, 256, 128), policy_obs_key="state",
        value_hidden_layer_sizes=(512, 256, 128), value_obs_key="privileged_state",
    )
    brax = networks.make_inference_fn(architecture)(params[:2], deterministic=True)
    infer = jax.jit(jax.vmap(lambda obs: brax({"state": obs}, jax.random.PRNGKey(0))[0]))
    expected = np.asarray(infer(jnp.asarray(observations)))
    actual = np.stack([policy(obs) for obs in observations])
    error = float(np.max(np.abs(expected - actual)))
    begin = perf_counter_ns()
    for _ in range(20):
        for obs in observations:
            policy(obs)
    latency = (perf_counter_ns() - begin) / (2000 * 1e6)
    if error >= 1e-5 or latency >= 1.0 or not np.isfinite(error):
        raise RuntimeError(f"{checkpoint}: parity error {error:.6g}, mean CPU latency {latency:.3f} ms")
    return {"max_abs_diff": error, "mean_cpu_ms": latency, "observations": 100}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ROLES:
        parser.add_argument("--" + role.replace("_", "-"), type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "models")
    parser.add_argument("--reference", action="store_true",
                        help="Allow a partial policy set in an explicitly chosen reference directory")
    args = parser.parse_args()
    selected = {role: getattr(args, role) for role in ROLES if getattr(args, role)}
    default_output = Path(__file__).parent / "models"
    if not selected or (set(selected) not in (set(LEGACY_ROLES), set(SPRINT6_ROLES), set(SPRINT7_ROLES))
                        and not args.reference):
        parser.error("Supply one complete set of deployment policies")
    if args.reference and args.output.resolve() == default_output.resolve():
        parser.error("Reference exports require a separate output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary:
        prepared = Path(temporary)
        results = {}
        for role, path in selected.items():
            path = path.resolve(strict=True)
            model = prepared / f"{role}_54d.npz"
            np.savez_compressed(model, **extract(path))
            results[role] = {"checkpoint": str(path), "artifact": str(args.output.resolve() / model.name),
                             "sha256": sha256(model.read_bytes()).hexdigest(), **verify(path, model)}
            print(role, results[role], flush=True)
        (prepared / "validation.json").write_text(json.dumps(results, indent=2) + "\n")
        for file in prepared.iterdir():
            file.replace(args.output / file.name)


if __name__ == "__main__":
    main()
