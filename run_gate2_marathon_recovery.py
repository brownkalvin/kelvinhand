"""Run the bounded, failure-driven Gate 2 recovery cycles."""

from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from run_gate2_benchmark import LOGS, ROOT, benchmark, primitive_stress
from run_gate2_marathon import STATE, TURN, rank, write

CLEARANCE = "--yaw-open-clearance-between-yaws"
GPU = {**os.environ, "JAX_PLATFORMS": "cuda", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
       "PYTHONUNBUFFERED": "1"}
CPU = {**os.environ, "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
COMMAND = "cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_marathon_recovery.py"


def status(phase, value, notes=""):
  content = re.sub(rf"^(\| {re.escape(phase)} · .* \| )\w+( \|)$",
                   rf"\g<1>{value}\2", STATE.read_text(), flags=re.M)
  write(STATE, content + notes)


def progress(directory, result):
  write(directory / "decision.json", json.dumps(result, indent=2) + "\n")


def report_row(row):
  return (f"{row['passed_seeds']}/20, {row['drops']} drops, {row['retries']} retries. "
          f"Taxonomy `{row['output']}/taxonomy_report.md`.")


def evaluate(output, checkpoints, use_clearance):
  return benchmark(output, 20, 17, True, checkpoints, 3, 10,
                   extra_flags=(CLEARANCE,) if use_clearance else ())


def failure_rows(row):
  with (Path(row["output"]) / "summary.csv").open() as stream:
    return [trial for trial in csv.DictReader(stream) if trial["status"] != "PASS"]


def buckets(row):
  scores = {"turn": 0, "yaw": 0, "roll": 0}
  for trial in failure_rows(row):
    err = trial["last_error"].lower()
    if re.search(r"turn u timeout at turn [23]/", err):
      scores["turn"] += 1
    elif "yaw timeout" in err or "during yaw" in err and "detent" in err:
      scores["yaw"] += 1
    elif "roll timeout" in err or "during roll" in err and "detent" in err:
      scores["roll"] += 1
  return scores


def trace_yaw_handoffs(best, output):
  output.mkdir(parents=True, exist_ok=True)
  source = ROOT / "solve_sim.py"
  text = source.read_text()
  marker = "    set_contact_mode(mode)\n"
  line = '''    if mode == "yaw":
      print(f"YAW TRACE preceding={last_skill} x_mm={1000*d.site_xpos[cube_sid][0]:.6f}")
'''
  if text.count(marker) != 1:
    raise ValueError("Could not locate Yaw entry point for read-only tracing")
  replay = output / "trace_solver.py"
  instrumented = text.replace(marker, line + marker)
  replay.write_text(
      f"exec(compile({instrumented!r}, {str(source)!r}, 'exec'),"
      f" {{'__name__': '__main__', '__file__': {str(source)!r}}})\n"
  )
  flags = json.loads((Path(best["output"]) / "settings.json").read_text())["solver_flags"]
  candidates = [row for row in failure_rows(best) if "YAW TIMEOUT" in row["last_error"]]
  cpus = sorted(os.sched_getaffinity(0))

  def trace_one(i, row):
    seed = int(row["seed"])
    path = output / f"seed_{seed}.log"
    if not path.exists() or "SOLVE INCOMPLETE" not in path.read_text():
      with path.open("w") as log:
        subprocess.run(["taskset", "-c", str(cpus[i % len(cpus)]), sys.executable,
                        "-u", str(replay), *flags, "--seed", str(seed)], env=CPU,
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    log = path.read_text()
    if row["last_error"] not in log:
      raise RuntimeError(f"Seed {seed} trace did not reproduce baseline. See {path}")
    matches = re.findall(r"YAW TRACE preceding=(\w+) x_mm=([\d.]+)", log)
    if not matches:
      raise RuntimeError(f"Missing Yaw entry in {path}")
    preceding, x = matches[-1]
    position = re.search(r"cube=\[([\d.]+)", row["last_error"])
    return {"seed": seed, "preceding": preceding, "start_mm": float(x),
            "end_mm": 1000 * float(position[1]) if position else None}

  with ThreadPoolExecutor(max_workers=8) as pool:
    pending = [pool.submit(trace_one, i, row) for i, row in enumerate(candidates)]
    return [job.result() for job in pending]


def enable_yaw_clearance():
  source = ROOT / "solve_sim.py"
  original = source.read_text()
  edits = {
      '  parser.add_argument("--turn-relax-steps"':
          f'  parser.add_argument("{CLEARANCE}", action="store_true")\n'
          '  parser.add_argument("--turn-relax-steps"',
      '    yaw_relax_ok = (':
          '    clearance = (args.yaw_open_clearance_between_yaws and not args.demo_physics\n'
          '                 and mode == "yaw" and last_skill == "yaw")\n'
          '    if clearance:\n'
          '      relax_n, relax_alpha = 5, 1.0\n'
          '    yaw_relax_ok = (',
      'and yaw_relax_ok and m.nkey':
          'and (yaw_relax_ok or clearance) and m.nkey',
      'and (mode == "roll" or (mode == "yaw"':
          'and (clearance or mode == "roll" or (mode == "yaw"',
  }
  modified = original
  for old, new in edits.items():
    if modified.count(old) != 1:
      raise ValueError(f"Unexpected supervisor source near {old}")
    modified = modified.replace(old, new)
  write(source, modified)
  return source, original


def cycle_a(best):
  output = LOGS / "gate2_marathon_cycle2a"
  decision = output / "decision.json"
  if decision.exists():
    return json.loads(decision.read_text())
  status("2A", "IN_PROGRESS", f"\nCycle 2A resume: `{COMMAND}`.\n")
  traces = trace_yaw_handoffs(best, output / "traces")
  relevant = [r for r in traces if r["preceding"] == "yaw" and 72.5 <= r["start_mm"] <= 83.5
              and r["end_mm"] is not None and r["end_mm"] <= 52.0]
  keep = False
  if len(relevant) >= 2:
    solver, original = enable_yaw_clearance()
    try:
      tested = evaluate(output / "open_clearance", best["checkpoints"], True)
      keep = tested["drops"] == tested["retries"] == 0 and tested["passed_seeds"] > best["passed_seeds"]
    finally:
      if not keep:
        write(solver, original)
    status("2A", "PASSED" if keep else "FAILED",
           f"\nCycle 2A tested five-step open clearance. {report_row(tested)} "
           f"Retained: {keep}. Entry traces: `{traces}`.\n")
    if keep:
      best = tested
  else:
    status("2A", "SKIPPED", f"\nCycle 2A had {len(relevant)} matching transitions. Entry traces: `{traces}`.\n")
  result = {"winner": best, "clearance": keep}
  progress(output, result)
  return result


def training_params(role, best):
  checkpoints = best["checkpoints"]
  if role == "yaw":
    # Stage 2D begins with the Yaw checkpoint from the best Phase 1 trio.
    yaw = json.loads((LOGS / "gate2_sprint3_matrix_20/winner.json").read_text())["checkpoints"][1]
    return "AmazingHandCubeFlipYawReal", "yaw_stage2d_15m", yaw, 0.0001, {
        "max_action_delay": 2, "rear_reset_frac": 0.7, "rear_pos_min": [0.072, -.015, .0295],
        "rear_pos_max": [.082, .015, .05], "reset_pos_min": [.082, -.012, .0295],
        "reset_pos_max": [.096, .012, .05], "completion_min_x": .082, "forward_x_max": .082,
        "settle_steps_req": 2, "settle_twist_rad": .2094, "settle_vel_rad": 2.2, "njmax": 260,
        "reward_config.scales.forward": 12.0, "reward_config.scales.slice_twist": -21.0,
        "reward_config.scales.wrist_progress": 60.0,
    }
  if role == "turn":
    return "AmazingHandCubeTurnUReal", "turnU_stage2c_15m", str(ROOT / TURN[0]), 0.00015, {
        "max_action_delay": 2, "wrist_x_min": .086, "reset_history_between_moves": True,
        "reward_config.scales.wrist_guard": -180.0, "reward_config.scales.wrist_progress": 120.0,
    }
  return "AmazingHandCubeRoll90ZeroCam", "roll_stage3c_15m", checkpoints[2], 0.0001, {
      "max_action_delay": 2, "njmax": 180, "reward_config.scales.slice_twist": -29.7,
  }


def train(role, best, output):
  env_name, suffix, warm, rate, overrides = training_params(role, best)
  output.mkdir(parents=True, exist_ok=True)
  training = output / "training.log"
  command = [
      sys.executable, "mujoco_playground/rss2025/learning/train_jax_ppo.py",
      f"--env_name={env_name}", "--impl=warp", "--domain_randomization",
      f"--load_checkpoint_path={warm}", f"--suffix={suffix}", "--num_timesteps=15000000",
      f"--learning_rate={rate}", "--num_evals=5", "--num_videos=0", "--deterministic_eval",
      f"--playground_config_overrides={json.dumps(overrides)}",
  ]
  if not training.exists() or "Done training." not in training.read_text():
    if training.exists():
      training.rename(output / f"training_interrupted_{training.stat().st_mtime_ns}.log")
    print(f"{role} training driver {training}", flush=True)
    with training.open("w") as log:
      subprocess.run(command, env=GPU, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
  paths = re.findall(r"^Logs are being stored in: (.*)$", training.read_text(), re.M)
  if not paths:
    raise RuntimeError(f"Completed training has no run directory in {training}")
  return Path(paths[-1])


def isolated(role, run):
  checkpoints = sorted(p for p in (run / "checkpoints").glob("[0-9]*")
                       if (p / "commit_success.txt").is_file())
  if not checkpoints:
    raise RuntimeError(f"No complete checkpoints in {run}")
  output = run / "marathon_isolated.json"
  if role == "yaw":
    env = {**GPU}
    subprocess.run([sys.executable, "-u", "run_gate2_marathon_yaw_eval.py", str(run)],
                   cwd=ROOT, env=env, check=True)
    return json.loads(output.read_text())
  warp = run / "marathon_warp.json"
  if not warp.exists() or len(json.loads(warp.read_text())) < len(checkpoints):
    if role == "turn":
      command = [sys.executable, "-u", "verify_gate2_turnu.py", "--delay", "2",
                 "--output", str(warp), "--checkpoint", *(str(p) for p in checkpoints)]
    else:
      config = json.loads((run / "checkpoints/config.json").read_text())
      config["naconmax"] = 60 * 128
      command = [sys.executable, "-u", "verify_phase4_roll.py", "--delayed-only",
                 "--overrides", json.dumps(config), "--output", str(warp)]
      for p in checkpoints:
        command.extend(("--checkpoint", str(p)))
    result = subprocess.run(command, cwd=ROOT, env=GPU, check=False)
    if result.returncode not in (0, 1) or not warp.exists():
      raise RuntimeError(f"Warp evaluation failed for {run}")
  rows = json.loads(warp.read_text())
  for row in rows:
    if role == "turn":
      row["cpu"] = primitive_stress(row["checkpoint"], 8)
      row["passed"] = row["success"] >= 122 and row["drops"] == 0 and row["cpu"]["passed"]
    else:
      row["passed"] = row["success"] >= 122 and row["drops"] == 0 and row["peak_twist_deg"] < 25
  write(output, json.dumps(rows, indent=2) + "\n")
  return rows


def cycle_polish(label, role, incumbent):
  best = incumbent["winner"]
  output = LOGS / f"gate2_marathon_cycle{label.lower()}"
  decision = output / "decision.json"
  if decision.exists():
    return json.loads(decision.read_text())
  if not role:
    status(label, "SKIPPED", f"\nCycle {label} has no matching authorized failure category.\n")
    return incumbent
  status(label, "IN_PROGRESS", f"\nCycle {label}: {role} training. Resume with `{COMMAND}`.\n")
  run = train(role, best, output)
  rows = isolated(role, run)
  if role == "yaw":
    metric = lambda row: (row["passed"], row["cpu"]["scores"]["75"], -row["warp"]["drops"],
                          row["warp"]["seated_completions_per_episode"])
  elif role == "turn":
    metric = lambda row: (row["passed"], row["cpu"]["passed_seeds"], -row["drops"], row["success"])
  else:
    metric = lambda row: (row["passed"], -row["drops"], row["success"], -row["peak_twist_deg"])
  eligible_count = sum(row["passed"] for row in rows)
  trials = []
  for row in sorted(rows, key=metric, reverse=True)[:2]:
    ckpts = list(best["checkpoints"])
    ckpts[{"turn": 0, "yaw": 1, "roll": 2}[role]] = row["checkpoint"]
    trial = evaluate(output / Path(row["checkpoint"]).name, ckpts, incumbent["clearance"])
    trials.append({**trial, "isolated_passed": row["passed"]})
    if trial["passed"] and row["passed"]:
      break
  winner = max([best, *(row for row in trials if row["isolated_passed"])], key=rank)
  result = {**incumbent, "winner": winner, "polished": role}
  note = (f"\nCycle {label} polished {role}. Run `{run}`. Isolated report "
          f"`{run}/marathon_isolated.json`. {eligible_count} checkpoints qualified.\n")
  for trial in trials:
    note += f"- {report_row(trial)} Isolated qualifier: {trial['isolated_passed']}.\n"
  status(label, "PASSED" if eligible_count else "FAILED",
         note + f"\nLeading trio: {report_row(winner)}\n")
  progress(output, result)
  return result


def main():
  best = json.loads((LOGS / "gate2_sprint3_matrix_20/winner.json").read_text())
  if best["passed"]:
    for label in ("2", "2A", "2B", "2C"):
      status(label, "SKIPPED")
    winner = {"winner": best, "clearance": False}
  else:
    status("2", "IN_PROGRESS")
    winner = cycle_a(best)
    if not winner["winner"]["passed"]:
      counts = buckets(winner["winner"])
      primary = max(("turn", "yaw"), key=counts.__getitem__)
      if counts[primary] == 0 or counts["roll"] > counts[primary]:
        primary = None
      winner = cycle_polish("2B", primary, winner)
    else:
      primary = None
      status("2B", "SKIPPED")
    if not winner["winner"]["passed"]:
      counts = buckets(winner["winner"])
      secondary = "roll" if counts["roll"] >= 2 else ("turn" if primary == "yaw" else "yaw")
      winner = cycle_polish("2C", secondary, winner)
    else:
      status("2C", "SKIPPED")
    chosen = winner["winner"]
    qualifies = chosen["passed_seeds"] >= 16 and chosen["drops"] == chosen["retries"] == 0
    status("2", "PASSED" if qualifies else "FAILED",
           f"\nPhase 2 exit. {report_row(chosen)}\n")
  write(LOGS / "gate2_marathon_winner.json", json.dumps(winner, indent=2) + "\n")
  print(report_row(winner["winner"]), flush=True)


if __name__ == "__main__":
  main()
