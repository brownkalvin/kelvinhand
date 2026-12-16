"""Run gated Sprint 7 recovery and keep resumable benchmark evidence."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

from run_gate2_benchmark import LOGS, ROOT, benchmark, primitive_stress
from run_gate2_marathon import rank, write
from run_gate2_marathon_recovery import GPU
from gate2_sprint4_training import checkpoints

STATE = LOGS / "gate2_sprint7_state.md"
INC = json.loads((LOGS / "gate2_marathon_winner.json").read_text())["winner"]["checkpoints"]
ROLL = str(LOGS / "AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/checkpoints/000015728640")
STACK = [*INC[:2], ROLL]
FLAGS = ("--turnu-yaw-reseat", "off", "--limit-yaw-routes", "off", "--sprint7-uncurl")
BASE = LOGS / "gate2_sprint7"


def record(phase, status, notes):
  content = re.sub(rf"^(\| {phase} · .*? \| )\w+( \|)$",
                   rf"\g<1>{status}\2", STATE.read_text(), flags=re.M)
  write(STATE, content + "\n" + notes + "\n")


def evidence(score):
  root = Path(score["output"])
  out = f"{score['passed_seeds']}/20, {score['drops']} drops, {score['retries']} retries. `{root}`.\n\n"
  out += "\n".join(f"- `{p}`" for p in score["checkpoints"])
  out += "\n\n"
  report = (root / "taxonomy_report.md").read_text()
  out += "## Failure Taxonomy" + report.split("## Failure Taxonomy", 1)[1]
  out += "\n| Seed | Status | Drops | Retries |\n|---:|---|---:|---:|\n"
  with (root / "summary.csv").open() as stream:
    for row in csv.DictReader(stream):
      out += f"| {row['seed']} | {row['status']} | {row['drops']} | {row['retries']} |\n"
  return out


def phase1():
  path = BASE / "phase1.json"
  if path.exists():
    return json.loads(path.read_text())
  BASE.mkdir(exist_ok=True)
  row = benchmark(LOGS / "gate2_sprint7_phase1", 20, 14, True, STACK, 3, 10, extra_flags=FLAGS)
  write(path, json.dumps(row, indent=2) + "\n")
  record(1, "PASSED" if row["passed"] else "FAILED", "## Phase 1 panel\n\n" + evidence(row)
         + "\nResume with `./rl_env/bin/python -u run_gate2_sprint7.py phase2`.")
  return row


def phase2():
  path = BASE / "phase2.json"
  if path.exists():
    return json.loads(path.read_text())
  first = phase1()
  if first["passed_seeds"] >= 17 and first["drops"] == first["retries"] == 0:
    record(2, "SKIPPED", "Phase 1 met 17/20, with zero drops and retries.")
    write(path, json.dumps(first) + "\n")
    return first
  drift = set()
  panels = [first]
  comparison_path = BASE / "roll1_comparison.json"
  if comparison_path.exists():
    panels.append(json.loads(comparison_path.read_text()))
  for panel in panels:
    for trace in Path(panel["output"]).glob("seed_*.log"):
      pattern = r"(?:TURN U TIMEOUT at turn [23]/3|Turn [23]/3 settled).*?cube=\[([\d.]+)"
      if any(float(x) < .075 for x in re.findall(pattern, trace.read_text())):
        drift.add(int(trace.stem.split("_")[1]))
  if not drift:
    record(2, "SKIPPED", "No terminal Turn 2/3 or 3/3 timeout below 75 mm in the Phase 1 panel.")
    write(path, "null\n")
    return None
  record(2, "IN_PROGRESS", f"Qualifying drift seeds {', '.join(map(str, sorted(drift)))}. "
         "Resume with `./rl_env/bin/python -u run_gate2_sprint7.py phase2`.")
  stage = LOGS / "gate2_sprint7_phase2"
  stage.mkdir(exist_ok=True)
  log = stage / "training.log"
  config = {
      "spawn_table": "turn_u_stage2e_reset_bank.npz", "max_action_delay": 2,
      "wrist_x_min": .086, "wrist_drift_floor": .082, "turns_per_episode": 3,
      "reward_config.scales.wrist_guard": -120.0, "reward_config.scales.wrist_progress": 150.0,
      "reward_config.scales.backward_drift": -8.0, "reward_config.scales.forward_completion": 45.0,
  }
  if not log.exists() or "Done training." not in log.read_text():
    if log.exists():
      log.rename(stage / f"interrupted_{log.stat().st_mtime_ns}.log")
    with log.open("w") as stream:
      subprocess.run([
          sys.executable, "mujoco_playground/rss2025/learning/train_jax_ppo.py",
          "--env_name=AmazingHandCubeTurnUReal", "--impl=warp", "--domain_randomization",
          "--num_timesteps=15728640", "--num_evals=4", "--num_videos=0", "--deterministic_eval",
          "--learning_rate=0.0001", "--suffix=turnU_stage2e_fwd_15m",
          f"--load_checkpoint_path={INC[0]}", f"--playground_config_overrides={json.dumps(config)}",
      ], env=GPU, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
  run = Path(re.search(r"^Logs are being stored in: (.*)$", log.read_text(), re.M)[1])
  paths = checkpoints(run)
  warp = run / "sprint7_warp.json"
  result = subprocess.run([
      sys.executable, "-u", "verify_gate2_turnu.py", "--delay", "2", "--output", str(warp),
      "--overrides", json.dumps(config), "--checkpoint", *map(str, paths),
  ], env=GPU, cwd=ROOT, check=False)
  rows = json.loads(warp.read_text()) if warp.exists() else []
  if result.returncode not in (0, 1) or len(rows) != len(paths):
    raise RuntimeError("Incomplete Stage 2E isolated Warp evaluation")
  for r in rows:
    r["cpu"] = primitive_stress(r["checkpoint"], 8)
    r["qualified"] = (r["success"] >= 122 and r["drops"] == 0
                      and (r["mean_quarter_turn_end_x"] or 0) >= .084
                      and r["cpu"]["passed_seeds"] >= 6 and r["cpu"]["drops"] == 0)
  write(run / "sprint7_isolated.json", json.dumps(rows, indent=2) + "\n")
  ranked = sorted(rows, key=lambda r: (r["qualified"], r["cpu"]["passed_seeds"], r["success"]), reverse=True)
  panels = []
  for r in ranked[:2]:
    row = benchmark(stage / Path(r["checkpoint"]).name, 20, 16, True,
                    [r["checkpoint"], STACK[1], STACK[2]], 3, 10, extra_flags=FLAGS)
    panels.append({**row, "qualified": r["qualified"]})
  best = max(panels, key=lambda r: (r["qualified"], rank(r)))
  write(stage / "matrix.json", json.dumps(panels, indent=2) + "\n")
  qualifies = best["passed"] and best["qualified"]
  write(path, json.dumps(best if qualifies else None, indent=2) + "\n")
  notes = f"## Phase 2 results\n\nWarp and CPU data `{run}/sprint7_isolated.json`.\n\n"
  for r in rows:
    notes += (f"- `{r['checkpoint']}` {r['success']}/128, {r['drops']} drops, "
              f"mean x {r['mean_quarter_turn_end_x']} m, CPU {r['cpu']['passed_seeds']}/8. "
              f"Isolated qualifier {r['qualified']}.\n")
  notes += "\n" + "\n\n".join(evidence(p) for p in panels)
  record(2, "PASSED" if qualifies else "FAILED", notes)
  return best if qualifies else None


def comparison():
  path = BASE / "roll1_comparison.json"
  if path.exists():
    return json.loads(path.read_text())
  row = benchmark(LOGS / "gate2_sprint7_phase1_roll1", 20, 14, True, INC, 3, 10,
                  extra_flags=FLAGS)
  write(path, json.dumps(row, indent=2) + "\n")
  write(STATE, STATE.read_text() + "\n## Roll 1 comparison\n\n" + evidence(row))
  return row


def full():
  selection = BASE / "phase2.json"
  winner = json.loads(selection.read_text())
  if not winner or winner["passed_seeds"] < 16 or winner["drops"] or winner["retries"]:
    raise RuntimeError("The Sprint 7 composed stack has not qualified for the full gates")
  record(3, "IN_PROGRESS", "Resume with `./run_gate2_final_evals.sh --sprint7`.")
  plans = (("phase3b_zerocam_50_v7", 50, 45, False), ("phase4_stress_100_v7", 100, 85, True))
  rows = [benchmark(LOGS / name, size, goal, stress, winner["checkpoints"], 3, 10,
                    extra_flags=FLAGS) for name, size, goal, stress in plans]
  write(BASE / "full_gates.json", json.dumps(rows, indent=2) + "\n")
  passed = all(row["passed"] for row in rows)
  notes = "\n".join(f"- {r['passed_seeds']}/{r['total_seeds']}, {r['drops']} drops, {r['retries']} "
                    f"retries. `{r['output']}/taxonomy_report.md`." for r in rows)
  record(3, "IN_PROGRESS" if passed else "FAILED", notes)
  return passed


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("phase", choices=("phase1", "phase2", "comparison", "full"))
  command = parser.parse_args().phase
  if command == "full":
    raise SystemExit(0 if full() else 1)
  {"phase1": phase1, "phase2": phase2, "comparison": comparison}[command]()
