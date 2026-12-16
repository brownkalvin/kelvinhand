"""Verify zero-action initial-hold layer twist across randomized Warp environments."""

import argparse
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from mujoco_playground import registry
from mujoco_playground._src import wrapper


def run_hold_test(env_name: str, worlds: int, steps: int, seed: int, overrides: dict):
  cfg_overrides = {"naconmax": 60 * worlds, "njmax": 300}
  cfg_overrides.update(overrides)
  env = registry.load(env_name, config_overrides=cfg_overrides)
  hinge_jid = env.mj_model.joint("layer_hinge").id
  hinge_qadr = int(env.mj_model.jnt_qposadr[hinge_jid])
  cube_jid = env.mj_model.joint("cube_freejoint").id
  cube_qadr = int(env.mj_model.jnt_qposadr[cube_jid])

  model_keys, reset_keys = [
      jax.random.split(key, worlds)
      for key in jax.random.split(jax.random.PRNGKey(seed))
  ]
  envs = wrapper.wrap_for_brax_training(
      env,
      episode_length=env._config.episode_length,
      full_reset=True,
      randomization_fn=functools.partial(
          registry.get_domain_randomizer(env_name), rng=model_keys
      ),
  )
  reset = jax.jit(envs.reset)
  step = jax.jit(envs.step)

  state = reset(reset_keys)
  zero_action = jp.zeros((worlds, env.action_size), dtype=jp.float32)

  live = np.ones(worlds, dtype=bool)
  initial_twist = np.rad2deg(np.abs(np.asarray(state.data.qpos[:, hinge_qadr], dtype=np.float64)))
  max_twist = initial_twist.copy()
  dropped = np.zeros(worlds, dtype=bool)
  slipped = np.zeros(worlds, dtype=bool)

  start_x = np.asarray(state.data.qpos[:, cube_qadr])
  latency = (
      np.asarray(state.info["latency_steps"])
      if "latency_steps" in state.info
      else np.zeros(worlds, dtype=np.int32)
  )

  for t in range(1, steps + 1):
    state = step(state, zero_action)
    if "peak_layer_twist_deg" in state.metrics:
      cur_twist = np.asarray(state.metrics["peak_layer_twist_deg"], dtype=np.float64)
    else:
      cur_twist = np.rad2deg(np.abs(np.asarray(state.data.qpos[:, hinge_qadr], dtype=np.float64)))
    max_twist = np.maximum(max_twist, np.where(live, cur_twist, 0.0))

    if "dropped" in state.metrics:
      dropped |= live & (np.asarray(state.metrics["dropped"]) > 0)
    if "layer_slip" in state.metrics:
      slipped |= live & (np.asarray(state.metrics["layer_slip"]) > 0)
    else:
      slipped |= live & (cur_twist >= 45.0)

    live &= np.asarray(state.done) == 0
    if not live.any():
      break

  worst_idx = int(np.argmax(max_twist))
  worst_twist = float(max_twist[worst_idx])
  n_over_5 = int((max_twist >= 5.0).sum())
  n_slips = int(slipped.sum())
  n_drops = int(dropped.sum())
  passed = bool(worst_twist < 5.0 and n_slips == 0 and n_drops == 0)

  result = {
      "env": env_name,
      "seed": seed,
      "worlds": worlds,
      "steps": steps,
      "worst_world": worst_idx,
      "worst_twist_deg": worst_twist,
    "worst_initial_twist_deg": float(initial_twist.max()),
    "latency_counts": np.bincount(latency).tolist(),
      "worst_latency_steps": int(latency[worst_idx]),
      "worst_start_x": float(start_x[worst_idx]),
      "worlds_ge_5deg": n_over_5,
      "slips": n_slips,
      "drops": n_drops,
      "passed": passed,
  }
  print(
      f"[{env_name} seed={seed}] worst_world={worst_idx}, worst_twist={worst_twist:.3f} deg, "
      f"latency={int(latency[worst_idx])}, start_x={float(start_x[worst_idx]):.4f}, "
      f">=5deg={n_over_5}/{worlds}, slips={n_slips}, drops={n_drops}, passed={passed}",
      flush=True,
  )
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--env", type=str, default="AmazingHandCubeRoll90ZeroCam")
  parser.add_argument("--worlds", type=int, default=128)
  parser.add_argument("--steps", type=int, default=20)
  parser.add_argument("--seed", type=int, action="append", default=None)
  parser.add_argument("--overrides", type=str, default="{}")
  parser.add_argument("--output", type=Path, default=None)
  args = parser.parse_args()

  seeds = args.seed if args.seed else [42]
  overrides = json.loads(args.overrides)
  results = [run_hold_test(args.env, args.worlds, args.steps, s, overrides) for s in seeds]

  if args.output is not None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

  return all(r["passed"] for r in results)


if __name__ == "__main__":
  raise SystemExit(0 if main() else 1)
