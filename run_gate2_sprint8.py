"""Resumable Gate 2 Sprint 8 runner (Phase 1 sequential 1A/1B/1C + Phase 3 full exit gates)."""

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

from gate2_sprint4_training import checkpoints
from run_gate2_benchmark import LOGS, ROOT, benchmark
from run_gate2_marathon import rank, write
from run_gate2_marathon_recovery import GPU

STATE = LOGS / "gate2_sprint8_state.md"
BASE = LOGS / "gate2_sprint8"

TURNU_CKPT = str(LOGS / "AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640")
YAW_CKPT = str(LOGS / "AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640")
ROLL3D_CKPT = str(LOGS / "AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/checkpoints/000015728640")
ROLL3D_10M_CKPT = str(LOGS / "AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/checkpoints/000010485760")
ROLL1_CKPT = str(ROOT / "kelvinhand/checkpoints/roll_phase4_stage3b/000011796480")

BASELINE_CLEAN_SCORE = 11  # Verified clean 11/20, 0 drops, 0 retries for (turnu_2, yaw_2c_15m, roll_1)


def record(phase, status, notes):
  content = re.sub(rf"^(\| {phase} · .*? \| )\w+( \|)$",
                   rf"\g<1>{status}\2", STATE.read_text(), flags=re.M)
  write(STATE, content + "\n" + notes + "\n")


def append_state(notes):
  write(STATE, STATE.read_text() + "\n" + notes + "\n")


def evidence(score):
  root = Path(score["output"])
  total = score["total_seeds"]
  out = f"{score['passed_seeds']}/{total}, {score['drops']} drops, {score['retries']} retries. `{root}`.\n\n"
  out += "\n".join(f"- `{p}`" for p in score["checkpoints"])
  out += "\n\n"
  report = (root / "taxonomy_report.md").read_text()
  if "## Failure Taxonomy" in report:
    out += "## Failure Taxonomy" + report.split("## Failure Taxonomy", 1)[1]
  out += "\n| Seed | Status | Drops | Retries |\n|---:|---|---:|---:|\n"
  with (root / "summary.csv").open() as stream:
    for row in csv.DictReader(stream):
      out += f"| {row['seed']} | {row['status']} | {row['drops']} | {row['retries']} |\n"
  return out


def step1a():
  BASE.mkdir(exist_ok=True)
  path = BASE / "step1a.json"
  if path.exists():
    return json.loads(path.read_text())
  flags = ("--turnu-roll360-recovery", "off", "--swap-3yaw-route", "off")
  row = benchmark(LOGS / "gate2_sprint8_1a_roll3d", 20, 12, True,
                  (TURNU_CKPT, YAW_CKPT, ROLL3D_CKPT), 3, 10, extra_flags=flags)
  keep_roll3d = row["passed_seeds"] >= 12 and row["drops"] == 0 and row["retries"] == 0
  selected_roll = ROLL3D_CKPT if keep_roll3d else ROLL1_CKPT
  best_score = row["passed_seeds"] if keep_roll3d else BASELINE_CLEAN_SCORE
  data = {
      "step": "1A",
      "result": row,
      "keep_roll3d": keep_roll3d,
      "selected_roll": selected_roll,
      "best_score": best_score,
      "flags": list(flags),
  }
  write(path, json.dumps(data, indent=2) + "\n")
  decision = (f"Keep Roll 3D (`{ROLL3D_CKPT}`)" if keep_roll3d
              else f"Retain Roll 1 (`{ROLL1_CKPT}`, baseline 11/20)")
  append_state(f"## Step 1A — Clean Roll 3D Promotion\n\nDecision: {decision}.\n\n" + evidence(row))
  return data


def step1b():
  BASE.mkdir(exist_ok=True)
  path = BASE / "step1b.json"
  if path.exists():
    return json.loads(path.read_text())
  prev = step1a()
  flags = ("--turnu-roll360-recovery", "on", "--swap-3yaw-route", "off")
  row = benchmark(LOGS / "gate2_sprint8_1b_roll360", 20, prev["best_score"] + 1, True,
                  (TURNU_CKPT, YAW_CKPT, prev["selected_roll"]), 3, 10, extra_flags=flags)
  keep_roll360 = row["passed_seeds"] > prev["best_score"] and row["drops"] == 0 and row["retries"] == 0
  best_score = row["passed_seeds"] if keep_roll360 else prev["best_score"]
  data = {
      "step": "1B",
      "result": row,
      "selected_roll": prev["selected_roll"],
      "keep_roll360": keep_roll360,
      "best_score": best_score,
      "flags": list(flags),
  }
  write(path, json.dumps(data, indent=2) + "\n")
  decision = "KEEP `--turnu-roll360-recovery on`" if keep_roll360 else "DROP `--turnu-roll360-recovery`"
  append_state(f"## Step 1B — Inter-Turn `roll x 4` Forward-Walk\n\nDecision: {decision} (prev best {prev['best_score']}/20).\n\n" + evidence(row))
  return data


def step1c():
  BASE.mkdir(exist_ok=True)
  path = BASE / "step1c.json"
  if path.exists():
    return json.loads(path.read_text())
  prev = step1b()
  roll360_val = "on" if prev["keep_roll360"] else "off"
  flags = ("--turnu-roll360-recovery", roll360_val, "--swap-3yaw-route", "on")
  row = benchmark(LOGS / "gate2_sprint8_1c_r_route", 20, prev["best_score"] + 1, True,
                  (TURNU_CKPT, YAW_CKPT, prev["selected_roll"]), 3, 10, extra_flags=flags)
  keep_swap = row["passed_seeds"] > prev["best_score"] and row["drops"] == 0 and row["retries"] == 0
  best_score = row["passed_seeds"] if keep_swap else prev["best_score"]
  winning_flags = ["--turnu-roll360-recovery", roll360_val,
                   "--swap-3yaw-route", "on" if keep_swap else "off"]
  data = {
      "step": "1C",
      "result": row,
      "selected_roll": prev["selected_roll"],
      "keep_roll360": prev["keep_roll360"],
      "keep_swap_3yaw": keep_swap,
      "best_score": best_score,
      "winning_flags": winning_flags,
      "flags": list(flags),
  }
  write(path, json.dumps(data, indent=2) + "\n")
  decision = "KEEP `--swap-3yaw-route on`" if keep_swap else "DROP `--swap-3yaw-route`"
  append_state(f"## Step 1C — Surgical 3-Yaw Route Swap\n\nDecision: {decision} (prev best {prev['best_score']}/20).\n\n" + evidence(row))
  return data


def phase1():
  BASE.mkdir(exist_ok=True)
  path = BASE / "phase1.json"
  if path.exists():
    return json.loads(path.read_text())
  a = step1a()
  b = step1b()
  c = step1c()

  # Determine winning panel output
  if c["keep_swap_3yaw"]:
    winning_result = c["result"]
  elif b["keep_roll360"]:
    winning_result = b["result"]
  elif a["keep_roll3d"]:
    winning_result = a["result"]
  else:
    winning_result = {
        "checkpoints": [TURNU_CKPT, YAW_CKPT, ROLL1_CKPT],
        "passed_seeds": BASELINE_CLEAN_SCORE,
        "total_seeds": 20,
        "drops": 0,
        "retries": 0,
        "output": str(LOGS / "gate2_sprint3_matrix_20/turnu_2_yaw_2c_15m_roll_1"),
    }

  summary = {
      "winning_checkpoints": [TURNU_CKPT, YAW_CKPT, c["selected_roll"]],
      "winning_flags": c["winning_flags"],
      "best_score": c["best_score"],
      "drops": winning_result["drops"],
      "retries": winning_result["retries"],
      "winning_output": winning_result["output"],
      "qualified_for_phase3": c["best_score"] >= 17 and winning_result["drops"] == 0 and winning_result["retries"] == 0,
      "steps": {"1A": a["result"]["passed_seeds"], "1B": b["result"]["passed_seeds"], "1C": c["result"]["passed_seeds"]},
  }
  write(path, json.dumps(summary, indent=2) + "\n")

  table = (
      "## Phase 1 Summary Comparison\n\n"
      "| Step | Description | Score | Drops | Retries | Kept? |\n"
      "|---|---|---:|---:|---:|---|\n"
      f"| Baseline | Clean `turnu_2 + yaw_2c_15m + roll_1` | 11/20 | 0 | 0 | Baseline |\n"
      f"| 1A | Clean `Roll 3D` promotion | {a['result']['passed_seeds']}/20 | {a['result']['drops']} | {a['result']['retries']} | {a['keep_roll3d']} |\n"
      f"| 1B | `+ --turnu-roll360-recovery on` | {b['result']['passed_seeds']}/20 | {b['result']['drops']} | {b['result']['retries']} | {b['keep_roll360']} |\n"
      f"| 1C | `+ --swap-3yaw-route on` | {c['result']['passed_seeds']}/20 | {c['result']['drops']} | {c['result']['retries']} | {c['keep_swap_3yaw']} |\n\n"
      f"**Phase 1 Winning Stack ({summary['best_score']}/20, {summary['drops']} drops, {summary['retries']} retries):**\n"
      f"- Flags: `{' '.join(summary['winning_flags'])}`\n"
      f"- Output: `{summary['winning_output']}/taxonomy_report.md`\n"
  )
  record(1, "PASSED", table)
  if summary["qualified_for_phase3"]:
    record(2, "SKIPPED", "Phase 1 reached >= 17/20 with 0 drops and 0 retries; skipping Phase 2 polish.\n\n"
           "Next command: `cd /home/kelga/robotics && ./run_gate2_final_evals.sh --sprint8`")
  print(json.dumps(summary, indent=2), flush=True)
  return summary


def phase1_fix():
  BASE.mkdir(exist_ok=True)
  path = BASE / "phase1_fix.json"
  if path.exists():
    return json.loads(path.read_text())
  flags = ("--turnu-roll360-recovery", "on", "--swap-3yaw-route", "off")
  candidates = (
      ("roll1", "gate2_sprint8_fix_roll1", ROLL1_CKPT),
      ("roll3d_15m", "gate2_sprint8_fix_roll3d_15m", ROLL3D_CKPT),
      ("roll3d_10m", "gate2_sprint8_fix_roll3d_10m", ROLL3D_10M_CKPT),
  )
  results = {}
  for label, dirname, roll_ckpt in candidates:
    cpath = BASE / f"fix_{label}.json"
    if cpath.exists():
      results[label] = json.loads(cpath.read_text())
    else:
      row = benchmark(LOGS / dirname, 20, 17, True, (TURNU_CKPT, YAW_CKPT, roll_ckpt), 3, 10, extra_flags=flags)
      write(cpath, json.dumps(row, indent=2) + "\n")
      results[label] = row
  best_label, best = max(
      results.items(),
      key=lambda kv: (kv[1]["drops"] == 0 and kv[1]["retries"] == 0, kv[1]["passed_seeds"]),
  )
  summary = {
      "winning_label": best_label,
      "winning_checkpoints": best["checkpoints"],
      "winning_flags": list(flags),
      "best_score": best["passed_seeds"],
      "drops": best["drops"],
      "retries": best["retries"],
      "winning_output": best["output"],
      "qualified_for_phase3": best["passed_seeds"] >= 17 and best["drops"] == 0 and best["retries"] == 0,
      "candidates": {k: {"passed": v["passed_seeds"], "drops": v["drops"], "retries": v["retries"], "output": v["output"]}
                     for k, v in results.items()},
  }
  write(path, json.dumps(summary, indent=2) + "\n")
  write(BASE / "phase1.json", json.dumps(summary, indent=2) + "\n")
  table = (
      "## Phase 1 (Fix A: `next_skill=remaining[0]` + Fix B: upright-only `rollx4`)\n\n"
      "| Candidate | Roll Checkpoint | Score | Drops | Retries |\n"
      "|---|---|---:|---:|---:|\n"
      + "\n".join(
          f"| `{k}` | `{Path(v['checkpoints'][2]).parent.parent.name}/{Path(v['checkpoints'][2]).name}` "
          f"| {v['passed_seeds']}/20 | {v['drops']} | {v['retries']} |"
          for k, v in results.items()
      )
      + f"\n\n### Winning Panel (`{best_label}`)\n\n"
      + evidence(best)
  )
  record(1, "PASSED", table)
  if summary["qualified_for_phase3"]:
    record(2, "SKIPPED", "Phase 1 (Fix A/B) reached >= 17/20 with 0 drops and 0 retries; skipping Phase 2 polish.\n\n"
           "Next command: `cd /home/kelga/robotics && ./run_gate2_final_evals.sh --sprint8`")
  print(json.dumps(summary, indent=2), flush=True)
  return summary


def phase1_v2():
  BASE.mkdir(exist_ok=True)
  path = BASE / "phase1_v2.json"
  if path.exists():
    return json.loads(path.read_text())
  flags = ("--turnu-roll360-recovery", "on", "--swap-3yaw-route", "off")
  candidates = (
      ("roll1", "gate2_sprint8_v2_roll1", ROLL1_CKPT),
      ("roll3d_15m", "gate2_sprint8_v2_roll3d", ROLL3D_CKPT),
  )
  results = {}
  for label, dirname, roll_ckpt in candidates:
    cpath = BASE / f"v2_{label}.json"
    if cpath.exists():
      results[label] = json.loads(cpath.read_text())
    else:
      row = benchmark(LOGS / dirname, 20, 17, True, (TURNU_CKPT, YAW_CKPT, roll_ckpt), 3, 10, extra_flags=flags)
      write(cpath, json.dumps(row, indent=2) + "\n")
      results[label] = row
  best_label, best = max(
      results.items(),
      key=lambda kv: (kv[1]["drops"] == 0 and kv[1]["retries"] == 0, kv[1]["passed_seeds"]),
  )
  summary = {
      "winning_label": best_label,
      "winning_checkpoints": best["checkpoints"],
      "winning_flags": list(flags),
      "best_score": best["passed_seeds"],
      "drops": best["drops"],
      "retries": best["retries"],
      "winning_output": best["output"],
      "qualified_for_phase3": best["passed_seeds"] >= 17 and best["drops"] == 0 and best["retries"] == 0,
      "candidates": {k: {"passed": v["passed_seeds"], "drops": v["drops"], "retries": v["retries"], "output": v["output"]}
                     for k, v in results.items()},
  }
  write(path, json.dumps(summary, indent=2) + "\n")
  write(BASE / "phase1.json", json.dumps(summary, indent=2) + "\n")
  table = (
      "## Phase 1 v2 (Fix B + Fix C1 post-TurnU square-up + Fix C2 pre-Yaw < 74 mm guard)\n\n"
      "| Candidate | Roll Checkpoint | Score | Drops | Retries |\n"
      "|---|---|---:|---:|---:|\n"
      + "\n".join(
          f"| `{k}` | `{Path(v['checkpoints'][2]).parent.parent.name}/{Path(v['checkpoints'][2]).name}` "
          f"| {v['passed_seeds']}/20 | {v['drops']} | {v['retries']} |"
          for k, v in results.items()
      )
      + f"\n\n### Winning Panel (`{best_label}`)\n\n"
      + evidence(best)
  )
  record(1, "PASSED", table)
  if summary["qualified_for_phase3"]:
    record(2, "SKIPPED", "Phase 1 v2 reached >= 17/20 with 0 drops and 0 retries; skipping Phase 2 polish.\n\n"
           "Next command: `cd /home/kelga/robotics && ./run_gate2_final_evals.sh --sprint8`")
  print(json.dumps(summary, indent=2), flush=True)
  return summary


def phase2():
  BASE.mkdir(exist_ok=True)
  path = BASE / "phase2.json"
  if path.exists():
    return json.loads(path.read_text())
  stage = LOGS / "gate2_sprint8_phase2"
  stage.mkdir(exist_ok=True)
  log = stage / "training.log"
  record(2, "IN_PROGRESS",
         "Training `roll_stage3e_15m` (warm-start from `roll_3d_15m/000015728640`, 1.25x `slice_twist=-27.5`, `lr=8e-5`, `max_action_delay=2`).\n\n"
         f"- Trainer log: `{log}`\n"
         "- Resume command: `cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_sprint8.py phase2 >> logs/gate2_sprint8_phase2_driver.log 2>&1`")
  config = {"max_action_delay": 2, "njmax": 180, "reward_config.scales.slice_twist": -27.5}
  if not log.exists() or "Done training." not in log.read_text():
    if log.exists():
      log.rename(stage / f"interrupted_{log.stat().st_mtime_ns}.log")
    with log.open("w") as stream:
      subprocess.run([
          sys.executable, "mujoco_playground/rss2025/learning/train_jax_ppo.py",
          "--env_name=AmazingHandCubeRoll90ZeroCam", "--impl=warp", "--domain_randomization",
          "--num_timesteps=15728640", "--num_evals=4", "--num_videos=0", "--deterministic_eval",
          "--learning_rate=8e-5", "--suffix=roll_stage3e_15m",
          f"--load_checkpoint_path={ROLL3D_CKPT}",
          f"--playground_config_overrides={json.dumps(config)}",
      ], env=GPU, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
  run = Path(re.search(r"^Logs are being stored in: (.*)$", log.read_text(), re.M)[1])
  paths = checkpoints(run)
  iso_path = run / "sprint8_isolated.json"
  rows = json.loads(iso_path.read_text()) if iso_path.exists() else []
  if len(rows) != len(paths):
    cmd = [
        sys.executable, "-u", "verify_phase4_roll.py", "--delayed-only",
        "--overrides", json.dumps(config), "--output", str(iso_path),
    ]
    for p in paths:
      cmd.extend(("--checkpoint", str(p)))
    result = subprocess.run(cmd, env=GPU, cwd=ROOT, check=False)
    rows = json.loads(iso_path.read_text()) if iso_path.exists() else []
    if result.returncode not in (0, 1) or len(rows) != len(paths):
      raise RuntimeError("Incomplete Roll Stage 3E isolated Warp evaluation")
  for r in rows:
    r["qualified"] = r["success"] >= 123 and r["drops"] == 0
  write(iso_path, json.dumps(rows, indent=2) + "\n")
  ranked = sorted(rows, key=lambda r: (r["qualified"], r["success"], -r["peak_twist_deg"]), reverse=True)
  flags = ("--turnu-roll360-recovery", "on", "--swap-3yaw-route", "off")
  panels = []
  for r in ranked[:2]:
    row = benchmark(stage / Path(r["checkpoint"]).name, 20, 16, True,
                    (TURNU_CKPT, YAW_CKPT, r["checkpoint"]), 3, 10, extra_flags=flags)
    panels.append({**row, "qualified_iso": r["qualified"], "iso_success": r["success"],
                   "iso_peak_twist_deg": r["peak_twist_deg"]})
  best = max(panels, key=lambda r: (r["drops"] == 0 and r["retries"] == 0, rank(r)))
  write(stage / "matrix.json", json.dumps(panels, indent=2) + "\n")
  qualifies = best["passed_seeds"] >= 16 and best["drops"] == 0 and best["retries"] == 0
  summary = {
      "run_dir": str(run),
      "isolated": rows,
      "panels": panels,
      "winning_checkpoints": best["checkpoints"],
      "winning_flags": list(flags),
      "best_score": best["passed_seeds"],
      "drops": best["drops"],
      "retries": best["retries"],
      "winning_output": best["output"],
      "qualified_for_phase3": qualifies,
  }
  write(path, json.dumps(summary, indent=2) + "\n")
  notes = f"## Phase 2 Results (`roll_stage3e_15m`)\n\nIsolated Warp data: `{iso_path}`.\n\n"
  for r in rows:
    notes += (f"- `{r['checkpoint']}`: {r['success']}/128, {r['drops']} drops, "
              f"peak twist {r['peak_twist_deg']:.2f} deg (isolated gate >=123/128: {r['qualified']})\n")
  notes += "\n" + "\n\n".join(evidence(p) for p in panels)
  record(2, "PASSED" if qualifies else "FAILED", notes)
  print(json.dumps(summary, indent=2), flush=True)
  return summary


def full():
  selection = BASE / "phase2.json"
  if not selection.exists():
    selection = BASE / "phase1.json"
  winner = json.loads(selection.read_text())
  if not winner or winner["best_score"] < 16 or winner["drops"] or winner["retries"]:
    raise RuntimeError("Sprint 8 stack has not qualified for full exit gates")
  record(3, "IN_PROGRESS", "Running full exit gates (`phase3b_zerocam_50_v8` and `phase4_stress_100_v8`).\n"
         "Resume with `cd /home/kelga/robotics && ./run_gate2_final_evals.sh --sprint8`.")
  plans = (
      ("phase3b_zerocam_50_v8", 50, 45, False),
      ("phase4_stress_100_v8", 100, 85, True),
  )
  rows = [
      benchmark(LOGS / name, size, goal, stress, winner["winning_checkpoints"], 3, 10,
                extra_flags=tuple(winner["winning_flags"]))
      for name, size, goal, stress in plans
  ]
  write(BASE / "full_gates.json", json.dumps(rows, indent=2) + "\n")
  passed = all(row["passed"] for row in rows)
  notes = "## Phase 3 Full Exit Gates\n\n" + "\n".join(
      f"- `{Path(r['output']).name}`: **{r['passed_seeds']}/{r['total_seeds']}**, "
      f"{r['drops']} drops, {r['retries']} retries ({'PASS' if r['passed'] else 'FAIL'}). "
      f"Taxonomy: `{r['output']}/taxonomy_report.md`"
      for r in rows
  )
  record(3, "IN_PROGRESS" if passed else "FAILED", notes)
  return passed


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("phase", choices=("step1a", "step1b", "step1c", "phase1", "phase1_fix", "phase1_v2", "phase2", "full"))
  cmd = parser.parse_args().phase
  if cmd == "full":
    raise SystemExit(0 if full() else 1)
  {"step1a": step1a, "step1b": step1b, "step1c": step1c, "phase1": phase1,
   "phase1_fix": phase1_fix, "phase1_v2": phase1_v2, "phase2": phase2}[cmd]()
