"""Rank 54-input TurnU checkpoints on first-attempt three-quarter-turn Warp DR."""

import argparse
import functools
import json
from pathlib import Path

import jax
import numpy as np

from mujoco_playground import registry
from mujoco_playground._src import wrapper
from solve_sim import load_brax_policy

ENV_NAME = "AmazingHandCubeTurnUReal"


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--delay", type=int, choices=(0, 2), required=True)
  parser.add_argument("--overrides", default="{}")
  parser.add_argument("--negative", action="store_true")
  args = parser.parse_args()
  env_name = "AmazingHandCubeTurnU_NegReal" if args.negative else ENV_NAME
  target_count = 1 if args.negative else 3
  worlds = 128
  env = registry.load(env_name, config_overrides={
      **json.loads(args.overrides),
      "naconmax": 60 * worlds, "max_action_delay": args.delay,
  })
  model_keys, reset_keys, actor_keys = [
      jax.random.split(key, worlds)
      for key in jax.random.split(jax.random.PRNGKey(43), 3)
  ]
  envs = wrapper.BraxDomainRandomizationVmapWrapper(
      env, functools.partial(registry.get_domain_randomizer(env_name), rng=model_keys),
  )

  @jax.jit
  def reset(keys):
    state = envs.reset(keys)
    if args.delay:
      # Balanced coverage of delays 1 and 2 across identical DR test worlds.
      delays = 1 + jax.random.permutation(jax.random.PRNGKey(44), worlds) % 2
      state.info["latency_steps"] = delays
    return state

  step = jax.jit(envs.step)
  results = json.loads(args.output.read_text()) if args.output.exists() else []
  completed = {row["checkpoint"] for row in results}
  for checkpoint in args.checkpoint:
    if str(checkpoint.resolve()) in completed:
      continue
    policy, actor_size, _ = load_brax_policy(checkpoint.resolve())
    if actor_size != 54:
      raise ValueError(f"{checkpoint}: actor observation size {actor_size}, expected 54")
    actions = jax.jit(jax.vmap(policy))
    state = reset(reset_keys)
    live = np.ones(worlds, dtype=bool)
    success = np.zeros(worlds, dtype=bool)
    dropped = np.zeros(worlds, dtype=bool)
    overshot = np.zeros(worlds, dtype=bool)
    timed_out = np.zeros(worlds, dtype=bool)
    finish_x = np.full(worlds, np.nan)
    completed_x = []
    last_turn_count = np.zeros(worlds)
    for _ in range(env._config.episode_length):
      action, _ = actions(state.obs, actor_keys)
      state = step(state, action)
      drops = np.asarray(state.metrics["dropped"]) > 0
      overshoots = np.asarray(state.metrics["detent_overshoot"]) > 0
      dropped |= live & drops
      overshot |= live & overshoots
      timed_out |= live & (np.asarray(state.info["turn_step"]) >= 200)
      turn_count = np.asarray(state.metrics["successes"])
      finished = live & (turn_count >= target_count) & ~drops & ~overshoots
      x = np.asarray(state.data.qpos[:, env._cube_qpos_adr])
      completed_x.extend(x[live & (turn_count > last_turn_count)].tolist())
      last_turn_count = turn_count
      finish_x[finished] = x[finished]
      success |= finished & (x >= 0.082)
      live &= ~finished & ~timed_out & (np.asarray(state.done) == 0)
      if not live.any():
        break
    row = {
        "checkpoint": str(checkpoint.resolve()), "episodes": worlds, "success": int(success.sum()),
        "drops": int(dropped.sum()), "overshoots": int(overshot.sum()),
        "quarter_turn_timeouts": int(timed_out.sum()),
        "min_completed_x": float(np.nanmin(finish_x)) if np.isfinite(finish_x).any() else None,
        "mean_quarter_turn_end_x": float(np.mean(completed_x)) if completed_x else None,
        "passed": bool(success.mean() >= 0.90 and not dropped.any()
                       and (args.delay != 0 or not overshot.any())),
    }
    if args.negative:
      row["passed"] = bool(
          row["success"] >= (115 if args.delay else 110) and row["drops"] == 0
          and (args.delay == 0 or (row["mean_quarter_turn_end_x"] or 0) >= .082)
          and (args.delay != 0 or row["overshoots"] == 0)
      )
    results.append(row)
    print(json.dumps(row), flush=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(results, indent=2) + "\n")
    temp.replace(args.output)

  return any(row["passed"] for row in results)


if __name__ == "__main__":
  raise SystemExit(0 if main() else 1)
