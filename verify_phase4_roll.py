"""Measure first-attempt Roll90ZeroCam success and substep twist under Warp DR."""

import argparse
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from mujoco_playground import registry
from mujoco_playground._src import wrapper
from solve_sim import load_brax_policy

ENV_NAME = "AmazingHandCubeRoll90ZeroCam"


def measure(checkpoint, env, step, reset, keys, seed):
  policy, actor_size, _ = load_brax_policy(checkpoint.resolve())
  if actor_size != 54:
    raise ValueError(f"{checkpoint} has {actor_size} actor inputs, expected 54")
  actions = jax.jit(jax.vmap(policy))
  state = reset(keys)
  action_rng = jax.random.key(seed)
  live = np.ones(len(keys), dtype=bool)
  success = np.zeros(len(keys), dtype=bool)
  dropped = np.zeros(len(keys), dtype=bool)
  max_twist = np.zeros(len(keys))
  for _ in range(env._config.episode_length):
    action_rng, subkey = jax.random.split(action_rng)
    action, _ = actions(state.obs, jax.random.split(subkey, len(keys)))
    state = step(state, action)
    step_peak = np.asarray(state.metrics["peak_layer_twist_deg"])
    max_twist = np.maximum(max_twist, np.where(live, step_peak, 0.0))
    success |= live & (np.asarray(state.metrics["reward/success"]) > 0)
    dropped |= live & (np.asarray(state.metrics["dropped"]) > 0)
    live &= np.asarray(state.done) == 0
    if not live.any():
      break
  return {
      "checkpoint": str(checkpoint),
      "episodes": len(keys),
      "success": int(success.sum()),
      "drops": int(dropped.sum()),
      "peak_twist_deg": float(max_twist.max()),
      "success_peak_twist_deg": float(max_twist[success].max()) if success.any() else None,
      "passed": bool(success.mean() >= .96 and dropped.mean() <= .01 and max_twist.max() < 28),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, action="append", required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--worlds", type=int, default=128)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--overrides", type=str, default="{}")
  parser.add_argument("--delayed-only", action="store_true")
  args = parser.parse_args()
  if args.worlds < 1:
    parser.error("--worlds must be positive")
  cfg_overrides = {"naconmax": 60 * args.worlds, "njmax": 300}
  cfg_overrides.update(json.loads(args.overrides))
  env = registry.load(ENV_NAME, config_overrides=cfg_overrides)
  model_keys, reset_keys = [
      # Brax's episode wrapper expects a trailing uint32 key dimension.
      jax.random.split(key, args.worlds) for key in jax.random.split(jax.random.PRNGKey(args.seed))
  ]
  envs = wrapper.wrap_for_brax_training(
      env, episode_length=env._config.episode_length, full_reset=True,
      randomization_fn=functools.partial(registry.get_domain_randomizer(ENV_NAME), rng=model_keys),
  )
  @jax.jit
  def reset(keys):
    state = envs.reset(keys)
    if args.delayed_only:
      state.info["latency_steps"] = 1 + jax.random.permutation(
          jax.random.PRNGKey(44), args.worlds,
      ) % 2
    return state
  step = jax.jit(envs.step)
  results = []
  for checkpoint in args.checkpoint:
    row = measure(checkpoint, env, step, reset, reset_keys, args.seed)
    results.append(row)
    print(json.dumps(row), flush=True)
  with args.output.open("x", encoding="utf-8") as stream:
    json.dump(results, stream, indent=2)
    stream.write("\n")
  return any(row["passed"] for row in results)


if __name__ == "__main__":
  raise SystemExit(0 if main() else 1)
