"""Run the sequential Sprint 9 Gate 2 panels and record resumable results."""

import json
from pathlib import Path
import shlex

from run_gate2_benchmark import LOGS, benchmark
from run_gate2_marathon import write


STATE = LOGS / "gate2_sprint9_state.md"
BASELINE = LOGS / "gate2_sprint8_v2_roll1"
PANELS = (
    ("1A", "1a_roll360_guards", ("--sprint9-roll360-guards", "on")),
    ("1B", "1b_turnu_unstall", ("--sprint9-turnu-unstall", "on")),
    ("1C (0.41)", "1c_scale041", ("--roll-action-scale", "0.41")),
    ("1C (0.39)", "1c_scale039", ("--roll-action-scale", "0.39")),
)
COMMAND = "cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_sprint9.py"


def solver_flags(config):
  return tuple(part for item in config.items() for part in item)


def record(rows, incumbent, checkpoints, running=None):
  completed = len(rows) == len(PANELS)
  eligible = incumbent["passed_seeds"] >= 14 and incumbent["passed_seeds"] < 17
  phase2 = "NOT_STARTED" if not completed or eligible else "SKIPPED"
  lines = [
      "# Gate 2 Sprint 9", "",
      "| Phase | Status |", "|---|---|",
      f"| 1 · Zero-training panels | {'PASSED' if completed else 'IN_PROGRESS'} |",
      f"| 2 · Bounded Roll polish | {phase2} |",
      "| 3 · Full gates, video and promotion | NOT_STARTED |",
      "| 4 · Production export | NOT_STARTED |",
      "| 5 · Hardware-fidelity SIL | NOT_STARTED |",
      "| 6 · Bring-up report and archival | NOT_STARTED |", "",
      "## Phase 1", "",
      "20 stress seeds per panel, delay 1, full hardware DR, 10 Hz ±3° gyro, 3 inter-turn relax steps, demo physics off, zero allowed route retries.", "",
      "| Panel | Status | Passed | Drops | Retries | Selection | Taxonomy |",
      "|---|---|---:|---:|---:|---|---|",
      f"| Sprint 8 v2 | PASSED | 13/20 | 0 | 0 | Baseline | `{BASELINE}/taxonomy_report.md` |",
  ]
  for label, row, accepted in rows:
    lines.append(f"| {label} | PASSED | {row['passed_seeds']}/20 | {row['drops']} | "
                 f"{row['retries']} | {'Accepted' if accepted else 'Rejected'} | `{row['output']}/taxonomy_report.md` |")
  for label, _, _ in PANELS[len(rows):]:
    status = "IN_PROGRESS" if running == label else "NOT_STARTED"
    lines.append(f"| {label} | {status} | | | | | |")
  lines += ["", "## Checkpoints", "", *(f"- `{path}`" for path in checkpoints), "",
            "## Selected flags", "", f"`{shlex.join(solver_flags(incumbent['config']))}`", "",
            "Both requested Roll overrides increase the default composed scale of 0.375. The 0.45 default applies to a Roll started at step zero.", ""]
  if completed:
    report = (Path(incumbent["output"]) / "taxonomy_report.md").read_text()
    lines += ["## Remaining failures in the selected stack", "", report.partition("## Failure Taxonomy")[2].strip(), ""]
    if incumbent["passed_seeds"] < 14:
      lines += ["Phase 2 requires a clean result of 14–16/20. The selected stack missed that range, so the full exit gates and downstream phases remain blocked.", "", "Next command: None under the Sprint 9 gate criteria."]
    elif eligible:
      lines += ["Next step: Check the selected taxonomy against the Phase 2 Roll-slip criterion."]
    else:
      lines += ["Next step: Configure `run_gate2_final_evals.sh` for the selected flags and checkpoints."]
  else:
    lines += [f"Next command: `{COMMAND}`"]
  write(STATE, "\n".join(lines) + "\n")


def main():
  settings = json.loads((BASELINE / "settings.json").read_text())["solver_flags"]
  checkpoints = tuple(settings[settings.index(flag) + 1] for flag in
                      ("--turnu_ckpt", "--yaw_ckpt", "--reorient_ckpt"))
  config = {"--turnu-roll360-recovery": "on", "--swap-3yaw-route": "off",
            "--sprint9-roll360-guards": "off", "--sprint9-turnu-unstall": "off"}
  before_scale = None
  incumbent = {"passed_seeds": 13, "output": str(BASELINE), "config": config}
  rows = []
  for label, name, (flag, value) in PANELS:
    if flag == "--roll-action-scale" and before_scale is None:
      before_scale = incumbent["config"]
    candidate = {**(before_scale if before_scale is not None else incumbent["config"]), flag: value}
    output = LOGS / f"gate2_sprint9_{name}"
    result_path = output / "result.json"
    record(rows, incumbent, checkpoints, running=label)
    if result_path.exists():
      result = json.loads(result_path.read_text())
      if result["config"] != candidate:
        raise ValueError(f"Saved candidate differs in {result_path}")
    else:
      result = benchmark(output, 20, 17, True, checkpoints, 3, 10,
                         extra_flags=solver_flags(candidate))
      result["config"] = candidate
      write(result_path, json.dumps(result, indent=2) + "\n")
    accepted = result["drops"] == result["retries"] == 0 and result["passed_seeds"] > incumbent["passed_seeds"]
    if accepted:
      incumbent = result
    rows.append((label, result, accepted))
    record(rows, incumbent, checkpoints)


if __name__ == "__main__":
  main()
