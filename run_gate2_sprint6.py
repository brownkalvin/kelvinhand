"""Run and resume the Sprint 6 isolation and composition gates."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from gate2_sprint4_training import checkpoints
from run_gate2_benchmark import LOGS, ROOT, benchmark
from run_gate2_marathon import write
from run_gate2_marathon_recovery import GPU

STATE = LOGS / "gate2_sprint6_state.md"
BASE = LOGS / "gate2_sprint6"
NEG = "AmazingHandCubeTurnU_NegReal"
INC = json.loads((LOGS / "gate2_marathon_winner.json").read_text())["winner"]["checkpoints"]
COMMAND = "cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_sprint6.py run"
FLAGS = ("--turnu-yaw-reseat", "off", "--limit-yaw-routes", "off")


def record(phase, state, notes):
  lines = STATE.read_text().splitlines()
  for i, line in enumerate(lines):
    if line.startswith(f"| {phase} · "):
      lines[i] = line.rsplit("|", 2)[0] + f"| {state} |"
      break
  write(STATE, "\n".join(lines) + "\n\n" + notes + "\n")


def train(name, environment, suffix, delay, rate, warm=None, extra=None):
  path = BASE / name
  path.mkdir(parents=True, exist_ok=True)
  log = path / "training.log"
  if not log.exists() or "Done training." not in log.read_text():
    if log.exists():
      log.rename(path / f"interrupted_{log.stat().st_mtime_ns}.log")
    config = {"max_action_delay": delay, **(extra or {})}
    args = [
        sys.executable, "mujoco_playground/rss2025/learning/train_jax_ppo.py",
        f"--env_name={environment}", "--impl=warp", "--domain_randomization",
        "--num_timesteps=15728640", "--num_evals=4", "--num_videos=0",
        "--deterministic_eval", f"--learning_rate={rate}", f"--suffix={suffix}",
        f"--playground_config_overrides={json.dumps(config)}",
    ]
    if warm:
      args.append(f"--load_checkpoint_path={warm}")
    print(f"Training log {log}", flush=True)
    with log.open("w") as stream:
      subprocess.run(args, cwd=ROOT, env=GPU, stdout=stream, stderr=subprocess.STDOUT, check=True)
  prefix = "Logs are being stored in: "
  run, = [Path(line.removeprefix(prefix)) for line in log.read_text().splitlines()
          if line.startswith(prefix)]
  return run


def smoke():
  import functools
  import jax
  import jax.numpy as jp
  from mujoco_playground import registry
  from mujoco_playground._src import wrapper

  env = registry.load(NEG, config_overrides={"naconmax": 16 * 60})
  keys, resets = [jax.random.split(k, 16) for k in jax.random.split(jax.random.PRNGKey(19))]
  batch = wrapper.BraxDomainRandomizationVmapWrapper(
      env, functools.partial(registry.get_domain_randomizer(NEG), rng=keys),
  )
  initial = jax.jit(batch.reset)(resets)
  state = jax.jit(batch.step)(initial, jp.zeros((16, 8), dtype=jp.float32))
  obs = state.obs["state"]
  finite = bool(jp.isfinite(obs).all())
  assert obs.shape == (16, 54) and finite and bool((obs[:, 52] == -1).all())
  assert bool((state.info["target_ang"] < 0).all())
  result = {"shape": list(obs.shape), "finite": finite, "target_rad": float(state.info["target_ang"][0])}
  BASE.mkdir(parents=True, exist_ok=True)
  write(BASE / "smoke.json", json.dumps(result, indent=2) + "\n")
  print(result, flush=True)


def evaluate_turn(run, delay):
  path = run / "sprint6_isolated.json"
  ckpts = checkpoints(run)
  if not ckpts:
    raise RuntimeError(f"No complete checkpoints in {run}")
  result = subprocess.run(
      [sys.executable, "-u", "verify_gate2_turnu.py", "--negative", "--delay", str(delay),
       "--output", str(path), "--checkpoint", *map(str, ckpts)], cwd=ROOT, env=GPU, check=False,
  )
  rows = json.loads(path.read_text()) if path.exists() else []
  if result.returncode not in (0, 1) or len(rows) != len(ckpts):
    raise RuntimeError(f"Incomplete isolated evaluation in {run}")
  return sorted(rows, key=lambda row: (row["passed"], row["success"], -row["overshoots"]), reverse=True)


def turn_notes(rows):
  return "\n".join(
      f"- `{r['checkpoint']}` {r['success']}/128, {r['drops']} drops, "
      f"{r['overshoots']} overshoots, mean finish x {r['mean_quarter_turn_end_x']} m."
      for r in rows
  )


def phase1():
  done = BASE / "turn_decision.json"
  if done.exists():
    return json.loads(done.read_text())
  record(1, "IN_PROGRESS", f"Resume with `{COMMAND}`. Trainer log `{BASE}/turn_stage1/training.log`.")
  if not (BASE / "smoke.json").exists():
    subprocess.run([sys.executable, "-u", __file__, "smoke"], cwd=ROOT, env=GPU, check=True)
  stage1 = train("turn_stage1", NEG, "turnU_neg_stage1_15m", 0, .0003)
  rows = evaluate_turn(stage1, 0)
  if not rows[0]["passed"]:
    record(1, "FAILED", "## Clockwise TurnU Stage 1\n\n" + turn_notes(rows)
           + "\n\nStage 2 is gated on at least 110/128 single turns, zero drops and zero overshoots.")
    write(done, "[]\n")
    return []
  record(1, "IN_PROGRESS", "## Clockwise TurnU Stage 1 passed\n\n" + turn_notes(rows)
         + f"\n\nStage 2 warm-start `{rows[0]['checkpoint']}`. Resume with `{COMMAND}`.")
  stage2 = train("turn_stage2", NEG, "turnU_neg_stage2_15m", 2, .00015, rows[0]["checkpoint"])
  rows = evaluate_turn(stage2, 2)
  qualified = [r["checkpoint"] for r in rows if r["passed"]][:2]
  record(1, "PASSED" if qualified else "FAILED", "## Clockwise TurnU Stage 2\n\n" + turn_notes(rows))
  write(done, json.dumps(qualified, indent=2) + "\n")
  return qualified


def phase2():
  done = BASE / "roll_decision.json"
  if done.exists():
    return json.loads(done.read_text())
  record(2, "IN_PROGRESS", f"Resume with `{COMMAND}`. Trainer log `{BASE}/roll/training.log`.")
  config = {"njmax": 180, "reward_config.scales.slice_twist": -26.4}
  run = train("roll", "AmazingHandCubeRoll90ZeroCam", "roll_stage3d_120x_15m", 2,
              .0001, INC[2], config)
  ckpts = checkpoints(run)
  path = run / "sprint6_isolated.json"
  if not path.exists():
    args = [sys.executable, "-u", "verify_phase4_roll.py", "--delayed-only", "--overrides",
            json.dumps({**config, "max_action_delay": 2}), "--output", str(path)]
    for p in ckpts:
      args.extend(("--checkpoint", str(p)))
    result = subprocess.run(args, cwd=ROOT, env=GPU, check=False)
    if result.returncode not in (0, 1) or not path.exists():
      raise RuntimeError("Roll Warp evaluation failed")
  rows = json.loads(path.read_text())
  if len(rows) != len(ckpts):
    raise RuntimeError("Incomplete Roll evaluation")
  passing = [r for r in rows if r["success"] >= 122 and r["drops"] == 0 and r["peak_twist_deg"] < 30]
  best = max(passing, key=lambda r: (r["success"], -r["peak_twist_deg"])) if passing else None
  detail = "\n".join(f"- `{r['checkpoint']}` {r['success']}/128, {r['drops']} drops, "
                     f"{r['peak_twist_deg']:.2f}° peak." for r in rows)
  record(2, "PASSED" if best else "FAILED", "## Roll Stage 3D\n\n" + detail
         + (f"\n\nSelected Roll `{best['checkpoint']}`." if best else ""))
  winner = best["checkpoint"] if best else None
  write(done, json.dumps(winner) + "\n")
  return winner


def phase3(turns, roll):
  if not turns:
    record(3, "SKIPPED", "The composed matrix requires a qualified delayed clockwise TurnU checkpoint.")
    return
  # Composition is isolated from legacy Sprint 5 experimental switches.
  record(3, "IN_PROGRESS", f"Resume with `{COMMAND}`.")
  output = LOGS / "gate2_sprint6_matrix_20"
  output.mkdir(exist_ok=True)
  regression = output / "single_negative_turn.log"
  args = [sys.executable, "solve_sim.py", "--scramble", "U'", "--hardware-controls", "--phase4-sensors",
          "--no-video", "--route-retries", "0", *FLAGS, "--turnu_ckpt", INC[0],
          "--yaw_ckpt", INC[1], "--reorient_ckpt", INC[2], "--turnu-neg-ckpt", turns[0]]
  cpu = {**GPU, "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
  if not regression.exists() or "FULL SOLVE SUCCEEDED" not in regression.read_text():
    with regression.open("w") as stream:
      subprocess.run(args, cwd=ROOT, env=cpu, stdout=stream, stderr=subprocess.STDOUT, check=False)
  trace = regression.read_text()
  if "FULL SOLVE SUCCEEDED" not in trace or "Turn 1/1 settled at -" not in trace:
    record(3, "FAILED", f"Clockwise one-move CPU regression failed. See `{regression}`.")
    return
  rows = []
  for i, turn in enumerate(turns, 1):
    for j, roll_path in enumerate([INC[2], *([roll] if roll else [])], 1):
      row = benchmark(output / f"neg_{i}_roll_{j}", 20, 16, True,
                      [INC[0], INC[1], roll_path], 3, 10,
                      extra_flags=(*FLAGS, "--turnu-neg-ckpt", turn))
      rows.append({**row, "turnu_neg": turn})
      write(output / "matrix.json", json.dumps(rows, indent=2) + "\n")
  best = max(rows, key=lambda r: (r["drops"] == r["retries"] == 0, r["passed_seeds"]))
  write(output / "winner.json", json.dumps(best, indent=2) + "\n")
  detail = "\n".join(f"- {r['passed_seeds']}/20, {r['drops']} drops, {r['retries']} retries. "
                     f"`{r['output']}/taxonomy_report.md`." for r in rows)
  taxonomy = (Path(best["output"]) / "taxonomy_report.md").read_text()
  record(3, "PASSED" if best["passed"] else "FAILED", detail + "\n\n" + taxonomy)


def full():
  path = LOGS / "gate2_sprint6_matrix_20" / "winner.json"
  winner = json.loads(path.read_text())
  if not winner["passed"]:
    raise RuntimeError("The 20-seed stack has not passed the Sprint 6 gate")
  plans = (
      ("Gate 1", "phase3b_zerocam_50_v6", 50, 45, False),
      ("Gate 2", "phase4_stress_100_v6", 100, 85, True),
  )
  record(4, "IN_PROGRESS", "Resume full evaluation with `./run_gate2_final_evals.sh --sprint6`.")
  evidence = {}
  for label, directory, total, goal, stress in plans:
    evidence[label] = benchmark(
        LOGS / directory, total, goal, stress, winner["checkpoints"], 3, 10,
        extra_flags=(*FLAGS, "--turnu-neg-ckpt", winner["turnu_neg"]),
    )
  write(BASE / "full_gates.json", json.dumps(evidence, indent=2) + "\n")
  passed = all(row["passed"] for row in evidence.values())
  notes = "\n".join(f"- {label} {r['passed_seeds']}/{r['total_seeds']}, {r['drops']} drops, "
                    f"{r['retries']} retries. `{r['output']}/taxonomy_report.md`."
                    for label, r in evidence.items())
  record(4, "IN_PROGRESS" if passed else "FAILED", notes)
  return passed


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("command", choices=("run", "smoke", "full"))
  command = parser.parse_args().command
  if command == "smoke":
    smoke()
  elif command == "full":
    raise SystemExit(0 if full() else 1)
  else:
    turns = phase1()
    roll = phase2()
    phase3(turns, roll)
