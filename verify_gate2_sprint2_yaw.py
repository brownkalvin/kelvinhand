"""Score Stage 2C Yaw checkpoints on delayed Warp and CPU rear-palm recovery."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import functools
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from run_gate2_benchmark import ROLL, YAW

ROOT = Path(__file__).resolve().parent
TURN = ROOT / "logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640"
PROBE_SEEDS = (9, 12, 14, 15, 20)
ENV_NAME = "AmazingHandCubeFlipYawReal"


def cpu_probes(checkpoint, output, depths=(68, 75), *, negative=False):
  output.mkdir(parents=True, exist_ok=True)
  cpus = sorted(os.sched_getaffinity(0))[:6]
  marker = re.compile(r"^Yaw recovery (PASS|FAIL) x=([\d.]+) m, drops=(\d+)", re.M)
  env = {**os.environ, "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

  def run_case(i, depth, seed):
    log = output / f"{depth}mm_seed_{seed}.log"
    match = marker.search(log.read_text()) if log.exists() else None
    if not match:
      command = [
          "taskset", "-c", str(cpus[i % len(cpus)]), sys.executable, "-u", "solve_sim.py",
          "--test-yaw-neg" if negative else "--test-yaw",
          "--initial-cube-x", str(depth / 1000), "--initial-cube-z", "0.0295",
          "--seed", str(seed), "--physics-dr-seed", str(seed), "--action-delay-steps", "1",
          "--gyro-hz", "10", "--gyro-noise-deg", "3", "--no-video", "--route-retries", "0",
          "--turnu_ckpt", str(TURN), "--reorient_ckpt", ROLL[0],
          "--yaw_ckpt", YAW[0] if negative else str(checkpoint),
      ]
      if negative:
        command.extend(("--yaw-neg-ckpt", str(checkpoint)))
      with log.open("w") as stream:
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
      match = marker.search(log.read_text())
    if not match:
      raise RuntimeError(f"Missing Yaw probe result in {log}")
    return {"depth_mm": depth, "seed": seed, "pass": match[1] == "PASS" and int(match[3]) == 0,
            "finish_x": float(match[2]), "drops": int(match[3])}

  cases = [(depth, seed) for depth in depths for seed in PROBE_SEEDS]
  with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
    results = [pool.submit(run_case, i, *case) for i, case in enumerate(cases)]
    rows = [future.result() for future in results]
  scores = {str(depth): sum(row["pass"] for row in rows if row["depth_mm"] == depth)
            for depth in depths}
  return {"scores": scores, "cases": rows, "passed": min(scores.values()) >= 4}


def warp_evaluator(run, *, env_name=ENV_NAME, delayed=True):
  import jax
  import numpy as np

  from mujoco_playground import registry
  from mujoco_playground._src import wrapper
  from solve_sim import load_brax_policy

  worlds = 128
  config = json.loads((run / "checkpoints/config.json").read_text())
  config["naconmax"] = 60 * worlds
  env = registry.load(env_name, config_overrides=config)
  model_keys, reset_keys, actor_keys = [
      jax.random.split(key, worlds) for key in jax.random.split(jax.random.PRNGKey(43), 3)
  ]
  envs = wrapper.BraxDomainRandomizationVmapWrapper(
      env, functools.partial(registry.get_domain_randomizer(env_name), rng=model_keys),
  )

  @jax.jit
  def reset(keys):
    state = envs.reset(keys)
    if delayed:
      state.info["latency_steps"] = 1 + jax.random.permutation(jax.random.PRNGKey(44), worlds) % 2
    return state

  step = jax.jit(envs.step)

  def measure(checkpoint):
    policy, actor_size, _ = load_brax_policy(checkpoint)
    if actor_size != 54:
      raise ValueError(f"{checkpoint} has {actor_size} actor inputs, expected 54")
    actions = jax.jit(jax.vmap(policy))
    state = reset(reset_keys)
    live = np.ones(worlds, dtype=bool)
    completions = np.zeros(worlds, dtype=int)
    dropped = np.zeros(worlds, dtype=bool)
    slipped = np.zeros(worlds, dtype=bool)
    for _ in range(config["episode_length"]):
      action, _ = actions(state.obs, actor_keys)
      state = step(state, action)
      completions += live & (np.asarray(state.metrics["reward/success"]) > 0)
      dropped |= live & (np.asarray(state.metrics["dropped"]) > 0)
      slipped |= live & (np.asarray(state.metrics["layer_slip"]) > 0)
      live &= np.asarray(state.done) == 0
      if not live.any():
        break
    mean = float(completions.mean())
    return {"episodes": worlds, "seated_completions_per_episode": mean,
            "slips": int(slipped.sum()), "drops": int(dropped.sum()),
            "passed": bool(mean >= 3.5 and slipped.mean() <= 0.06 and dropped.mean() <= 0.10)}

  return measure


def save(path, rows):
  temporary = path.with_suffix(".tmp")
  temporary.write_text(json.dumps(rows, indent=2) + "\n")
  temporary.replace(path)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", type=Path, nargs="?")
  parser.add_argument("--baseline", action="store_true")
  args = parser.parse_args()
  if args.baseline:
    output = ROOT / "logs/gate2_sprint2_triage"
    results = [{"checkpoint": str((ROOT / path).resolve()),
                "cpu": cpu_probes((ROOT / path).resolve(), output / f"yaw_{i}")}
               for i, path in enumerate(YAW, 1)]
    save(output / "rear_palm_baselines.json", results)
    for row in results:
      print(row["checkpoint"], row["cpu"]["scores"], flush=True)
    return True
  if args.run is None:
    parser.error("supply the training run directory")
  run = args.run.resolve(strict=True)
  output = run / "sprint2_yaw_scores.json"
  rows = json.loads(output.read_text()) if output.exists() else []
  by_path = {row["checkpoint"]: row for row in rows}
  checkpoints = sorted(p for p in (run / "checkpoints").glob("[0-9]*")
                       if (p / "commit_success.txt").is_file())
  if not checkpoints:
    raise ValueError(f"No completed checkpoints in {run}")
  measure = None
  for checkpoint in checkpoints:
    row = by_path.get(str(checkpoint))
    if row is None:
      if measure is None:
        measure = warp_evaluator(run)
      row = {"checkpoint": str(checkpoint), "warp": measure(checkpoint)}
      rows.append(row)
      save(output, rows)
    if "cpu" not in row:
      row["cpu"] = cpu_probes(checkpoint, run / "rear_palm_probes" / checkpoint.name)
      row["passed"] = row["warp"]["passed"] and row["cpu"]["passed"]
      save(output, rows)
    print(checkpoint.name, row["warp"], row["cpu"]["scores"], flush=True)
  return any(row["passed"] for row in rows)


if __name__ == "__main__":
  raise SystemExit(0 if main() else 1)
