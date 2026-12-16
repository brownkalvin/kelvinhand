"""Persistent Sprint 4 stress experiments."""

import argparse
import csv
import json
from pathlib import Path
import shutil

from run_gate2_benchmark import LOGS, benchmark
from run_gate2_marathon import write

STATE = LOGS / "gate2_sprint4_state.md"
PREVIOUS = LOGS / "gate2_marathon_winner.json"
ROLL3C = LOGS / "AmazingHandCubeRoll90ZeroCam-20261216-022254-roll_stage3c_15m/checkpoints/000015728640"
GUARD = "--inter-turn-seat-guard"


def phase1():
  decision_path = LOGS / "gate2_sprint4_phase1_decision.json"
  if decision_path.exists():
    print(decision_path)
    return
  incumbent = json.loads(PREVIOUS.read_text())["winner"]
  roll = list(incumbent["checkpoints"])
  roll[2] = str(ROLL3C)
  output = LOGS / "gate2_sprint4_phase1"
  source = LOGS / "gate2_marathon_cycle2c/000015728640"
  if not output.exists():
    shutil.copytree(source, output)
  roll_score = benchmark(output, 20, 17, True, roll, 3, 10)
  guard_score = benchmark(LOGS / "gate2_sprint4_phase1_seatguard", 20, 17, True,
                          incumbent["checkpoints"], 3, 10, extra_flags=(GUARD,))
  retain = (guard_score["passed_seeds"] > 11 and guard_score["drops"] == guard_score["retries"] == 0)
  best = guard_score if retain else incumbent
  decision = {"winner": best, "seat_guard": retain, "roll_trial": roll_score, "guard_trial": guard_score}
  write(decision_path, json.dumps(decision, indent=2) + "\n")
  with (output / "summary.csv").open() as stream:
    seeds = {row["seed"]: row for row in csv.DictReader(stream)}
  notes = "\n## Phase 1 results\n\n"
  for label, score in (("Roll 3C", roll_score), ("Seat guard", guard_score)):
    notes += (f"- {label} scored {score['passed_seeds']}/20 with {score['drops']} drops and "
              f"{score['retries']} retries. Taxonomy `{score['output']}/taxonomy_report.md`.\n")
  for seed in ("13", "14"):
    row = seeds[seed]
    notes += f"- Roll 3C seed {seed} {row['status']}. {row['last_error']}\n"
  notes += f"- Seat guard retained: {retain}.\n"
  notes += "\nSelected trio:\n\n" + "".join(f"- `{path}`\n" for path in best["checkpoints"])
  content = STATE.read_text()
  if "1 · Roll comparison and seat guard | IN_PROGRESS" in content:
    write(STATE, content.replace("1 · Roll comparison and seat guard | IN_PROGRESS",
                                 "1 · Roll comparison and seat guard | PASSED") + notes)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("phase", choices=("phase1",))
  parser.parse_args()
  phase1()
