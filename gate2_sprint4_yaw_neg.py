"""Train and validate negative Yaw with a two-stage curriculum."""

import argparse
import functools
import json
from pathlib import Path
import subprocess
import sys

from run_gate2_benchmark import LOGS, ROOT, benchmark
from run_gate2_marathon import write
from run_gate2_marathon_recovery import GPU
from run_gate2_sprint4 import GUARD
from gate2_sprint4_training import checkpoints, record, train

ENV = "AmazingHandCubeFlipYawNegReal"
BASE = LOGS / "gate2_sprint4_phase3"
COMMAND = "cd /home/kelga/robotics && ./rl_env/bin/python -u gate2_sprint4_yaw_neg.py run"


def smoke():
  import jax
  import jax.numpy as jp
  from mujoco_playground import registry
  from mujoco_playground._src import wrapper

  env = registry.load(ENV, config_overrides={"naconmax": 60 * 16, "njmax": 260})
  model_keys, reset_keys = [jax.random.split(key, 16) for key in jax.random.split(jax.random.PRNGKey(33))]
  batch = wrapper.BraxDomainRandomizationVmapWrapper(
      env, functools.partial(registry.get_domain_randomizer(ENV), rng=model_keys),
  )
  state = jax.jit(batch.reset)(reset_keys)
  stepped = jax.jit(batch.step)(state, jp.zeros((16, 8), dtype=jp.float32))
  shape = list(stepped.obs["state"].shape)
  finite = bool(jp.all(jp.isfinite(stepped.obs["state"])))
  result = {"actor_shape": shape, "finite": finite, "axis": list(env.AXIS)}
  if shape != [16, 54] or not finite or env.AXIS != (0.0, 0.0, -1.0):
    raise RuntimeError(f"Negative Yaw smoke check failed: {result}")
  BASE.mkdir(parents=True, exist_ok=True)
  write(BASE / "smoke.json", json.dumps(result, indent=2) + "\n")
  print(result, flush=True)


def isolated(run, stage):
  from verify_gate2_sprint2_yaw import cpu_probes, warp_evaluator

  output = run / "sprint4_isolated.json"
  rows = json.loads(output.read_text()) if output.exists() else []
  measured = {row["checkpoint"] for row in rows}
  measure = None
  for path in checkpoints(run):
    if str(path) in measured:
      continue
    if measure is None:
      measure = warp_evaluator(run, env_name=ENV, delayed=stage == 2)
    metrics = measure(path)
    passed = (metrics["seated_completions_per_episode"] >= 4
              and metrics["slips"] / metrics["episodes"] < .05)
    row = {"checkpoint": str(path), "warp": metrics}
    if stage == 2:
      row["cpu"] = cpu_probes(path, run / "sprint4_75mm" / path.name, depths=(75,), negative=True)
      passed &= row["cpu"]["passed"]
    row["passed"] = passed
    rows.append(row)
    write(output, json.dumps(rows, indent=2) + "\n")
    print(row["checkpoint"], metrics, row.get("cpu", {}).get("scores"), passed, flush=True)


def evaluate_isolated(run, stage):
  subprocess.run([sys.executable, "-u", __file__, "isolated", "--run", str(run),
                  "--stage", str(stage)], cwd=ROOT, env=GPU, check=True)
  return json.loads((run / "sprint4_isolated.json").read_text())


def summarize(rows):
  lines = []
  for row in rows:
    warp = row["warp"]
    cpu = row.get("cpu", {}).get("scores", {}).get("75")
    lines.append(f"- `{row['checkpoint']}` {warp['seated_completions_per_episode']:.3f} "
                 f"completions/episode, {warp['slips']}/128 slips, {warp['drops']}/128 drops"
                 + (f", {cpu}/5 at 75 mm" if cpu is not None else "") + f". Passed: {row['passed']}.")
  return "\n".join(lines)


def run(scratch=False):
  turn = json.loads((LOGS / "gate2_sprint4_phase2_decision.json").read_text())
  record(3, "IN_PROGRESS", f"Phase 3 resume command `{COMMAND}`.")
  if not (BASE / "smoke.json").is_file():
    subprocess.run([sys.executable, "-u", __file__, "smoke"], cwd=ROOT, env=GPU, check=True)
  props = {"njmax": 260, "settle_steps_req": 2, "settle_twist_rad": .2094, "settle_vel_rad": 2.2}
  stage1 = train(BASE / "stage1", ENV, "yawNeg_stage1_15m", turn["winner"]["checkpoints"][1], .0002,
                 {**props, "max_action_delay": 0})
  rows1 = evaluate_isolated(stage1, 1)
  eligible1 = [r for r in rows1 if r["passed"]]
  if not eligible1 and scratch:
    record(3, "IN_PROGRESS", "\nWarm-started negative Yaw missed Stage 1. "
           "Running the handoff's from-scratch alternative with a bounded goal-alignment reward.\n")
    props["reward_config.scales.goal_alignment"] = 2.0
    stage1 = train(BASE / "stage1_scratch", ENV, "yawNeg_stage1_scratch_15m", None, .0003,
                   {**props, "max_action_delay": 0})
    rows1 = evaluate_isolated(stage1, 1)
    eligible1 = [r for r in rows1 if r["passed"]]
  if not eligible1:
    record(3, "FAILED", "\n## Negative Yaw Stage 1 gate\n\n" + summarize(rows1)
           + f"\n\nStage 2 and composition await a passing Stage 1 checkpoint. Full evidence "
             f"`{stage1}/sprint4_isolated.json`.\n")
    return
  peak = max(eligible1, key=lambda r: r["warp"]["seated_completions_per_episode"])
  record(3, "IN_PROGRESS", "\n## Negative Yaw Stage 1 passed\n\n" + summarize(rows1)
         + f"\n\nStage 2 warm-start `{peak['checkpoint']}`. Resume with `{COMMAND}`.\n")
  stage2 = train(BASE / "stage2", ENV, "yawNeg_stage2_15m", peak["checkpoint"], .00012,
                 {**props, "max_action_delay": 2})
  rows2 = evaluate_isolated(stage2, 2)
  eligible2 = sorted((r for r in rows2 if r["passed"]),
                     key=lambda r: (r["cpu"]["scores"]["75"],
                                    r["warp"]["seated_completions_per_episode"]), reverse=True)
  tries = []
  for row in eligible2[:2]:
    flags = ["--yaw-neg-ckpt", row["checkpoint"]]
    if turn["seat_guard"]:
      flags.append(GUARD)
    trial = benchmark(BASE / Path(row["checkpoint"]).name, 20, 17, True,
                      turn["winner"]["checkpoints"], 3, 10, extra_flags=flags)
    tries.append({**trial, "yaw_neg_checkpoint": row["checkpoint"]})
    if trial["passed"]:
      break
  write(BASE / "matrix.json", json.dumps(tries, indent=2) + "\n")
  result = next((r for r in tries if r["passed"]), None)
  notes = "\n## Negative Yaw Stage 2 and composition\n\n" + summarize(rows2)
  for trial in tries:
    notes += (f"\n- {trial['passed_seeds']}/20, {trial['drops']} drops, {trial['retries']} retries. "
              f"Taxonomy `{trial['output']}/taxonomy_report.md`.")
  if not eligible2:
    notes += "\n\nThe CPU/Warp gate left no qualified candidate for the composed stress panel."
  if result:
    write(BASE / "winner.json", json.dumps(result, indent=2) + "\n")
  record(3, "PASSED" if result else "FAILED", notes + "\n")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("command", choices=("smoke", "isolated", "run"))
  parser.add_argument("--run", type=Path)
  parser.add_argument("--stage", type=int)
  parser.add_argument("--scratch", action="store_true")
  args = parser.parse_args()
  if args.command == "smoke":
    smoke()
  elif args.command == "isolated":
    isolated(args.run, args.stage)
  else:
    run(args.scratch)
