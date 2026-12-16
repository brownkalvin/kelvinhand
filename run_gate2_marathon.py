"""Resume composed stress evaluations for the Gate 2 marathon."""

import argparse
from itertools import product
import json

from run_gate2_benchmark import LOGS, ROOT, ROLL, benchmark

TURN = (
    "logs/AmazingHandCubeTurnUReal-20261215-230423-turnU_stage2b_wrist_15m/checkpoints/000007864320",
    "logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640",
)
YAW = (
    "logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640",
    "logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000011796480",
)
STATE = LOGS / "gate2_marathon_state.md"


def write(path, content):
  tmp = path.with_suffix(".tmp")
  tmp.write_text(content)
  tmp.replace(path)


def rank(row):
  return (row["drops"] == row["retries"] == 0, row["passed_seeds"], -row["drops"])


def matrix(jobs):
  root = LOGS / "gate2_sprint3_matrix_20"
  results = []
  for u, y in product(range(2), repeat=2):
    name = f"turnu_{u + 1}_yaw_2c_{('15m', '11m')[y]}"
    row = benchmark(root / f"{name}_roll_1", 20, 17, True, (TURN[u], YAW[y], ROLL[0]), 3, jobs)
    results.append({**row, "pair": name})
    write(root / "matrix.json", json.dumps(results, indent=2) + "\n")
  for row in sorted(results, key=rank, reverse=True)[:2]:
    turn, yaw, _ = row["checkpoints"]
    pair = row["pair"]
    result = benchmark(root / f"{pair}_roll_2", 20, 17, True, (turn, yaw, ROLL[1]), 3, jobs)
    results.append({**result, "pair": pair})
    write(root / "matrix.json", json.dumps(results, indent=2) + "\n")
  best = max(results, key=rank)
  write(root / "winner.json", json.dumps(best, indent=2) + "\n")
  if "1 · Initial matrix | IN_PROGRESS" in (content := STATE.read_text()):
    content = content.replace("1 · Initial matrix | IN_PROGRESS", "1 · Initial matrix | PASSED")
    summary = "\n## Phase 1 results\n\n| Combination | Passes | Drops | Retries |\n|---|---:|---:|---:|\n"
    for row in results:
      summary += (f"| {row['output'].rsplit('/', 1)[-1]} | {row['passed_seeds']}/20 | "
                  f"{row['drops']} | {row['retries']} |\n")
    summary += "\nThe selected trio, in TurnU, Yaw, Roll order:\n\n"
    summary += "".join(f"- `{path}`\n" for path in best["checkpoints"])
    report = LOGS / "gate2_sprint3_matrix_20" / best["output"].rsplit("/", 1)[-1] / "taxonomy_report.md"
    summary += f"\nFailure details are in `{report}`.\n"
    summary += "\nResume by opening the winning taxonomy before selecting Cycle 2A.\n\n"
    summary += f"```bash\ncat '{report}'\n```\n"
    write(STATE, content + summary)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("phase", choices=("matrix",))
  parser.add_argument("--jobs", type=int, default=10)
  args = parser.parse_args()
  if args.jobs < 1:
    parser.error("--jobs requires a positive value")
  matrix(args.jobs)


if __name__ == "__main__":
  main()
