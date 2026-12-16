"""Fixed, resumable Sprint 5 supervisor stress experiments."""

import argparse
import csv
import json
from pathlib import Path

from run_gate2_benchmark import LOGS, benchmark
from run_gate2_marathon import write

STATE = LOGS / "gate2_sprint5_state.md"
INCUMBENT = json.loads((LOGS / "gate2_marathon_winner.json").read_text())["winner"]["checkpoints"]
COMMAND = "cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_sprint5.py"


def set_phase(phase, status, detail):
  content = STATE.read_text()
  lines = content.splitlines()
  prefix = f"| {phase} · "
  for index, line in enumerate(lines):
    if line.startswith(prefix):
      lines[index] = line.rsplit("|", 2)[0] + f"| {status} |"
      break
  write(STATE, "\n".join(lines) + "\n\n" + detail + "\n")


def panel(name):
  settings = {"phase1": ("on", "on"), "reseat": ("on", "off"), "route": ("off", "on")}
  reseat, routes = settings[name]
  output = LOGS / ("gate2_sprint5_phase1" if name == "phase1" else f"gate2_sprint5_{name}")
  outcome = output / "sprint5_result.json"
  if outcome.exists():
    print(outcome, flush=True)
    return
  flags = ("--turnu-yaw-reseat", reseat, "--limit-yaw-routes", routes)
  score = benchmark(output, 20, 15 if name == "phase1" else 17, True, INCUMBENT, 3, 10,
                    extra_flags=flags)
  write(outcome, json.dumps(score, indent=2) + "\n")
  notes = (f"## {name} result\n\n{score['passed_seeds']}/20, "
           f"{score['drops']} drops, {score['retries']} retries. "
           f"Taxonomy `{output}/taxonomy_report.md`.\n\n")
  with (output / "summary.csv").open() as file:
    notes += "| Seed | Status | Drops | Retries | Terminal failure |\n|---:|---|---:|---:|---|\n"
    for row in csv.DictReader(file):
      error = row["last_error"].replace("|", "\\|")
      notes += f"| {row['seed']} | {row['status']} | {row['drops']} | {row['retries']} | {error} |\n"
  if name == "phase1":
    set_phase(1, "PASSED" if score["passed"] else "FAILED", notes)
  else:
    write(STATE, STATE.read_text() + "\n" + notes)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("panel", choices=("phase1", "reseat", "route"))
  panel(parser.parse_args().panel)
