"""Compare warm-start checkpoints before running the numbered exit gates."""

import argparse
from contextlib import redirect_stdout
from itertools import product
import json
from pathlib import Path
import re

import solve_sim

FLAGS = {"turn": "--turnu_ckpt", "yaw": "--yaw_ckpt", "roll": "--reorient_ckpt"}
REFERENCES = {
    "turn": solve_sim.TURNU_REAL_CKPT,
    "yaw": solve_sim.YAW_REAL_CKPT,
    "roll": solve_sim.ROLL_ZEROCAM_CKPT,
}
BASE = ["--route-retries", "0", "--no-video", "--gyro-hz", "10", "--gyro-noise-deg", "3",
        "--phase4-sensors", "--hardware-controls"]
VERIFIED = re.compile(r"\((\d+)(?: moves in|/\d+ moves verified)")
DIAGNOSTICS = {
    "turn": [
        ("U2_seated", ["--scramble", "U2", "--turn-final-min-x", ".084"]),
        ("U3_seated", ["--scramble", "U'", "--turn-final-min-x", ".084"]),
        ("U2_then_U3_seated", ["--test-turn-chain", "2", "3", "--turn-final-min-x", ".084"]),
    ],
    "yaw": [
        ("yaw_65mm", ["--test-yaw", "--initial-cube-x", ".065", "--initial-cube-z", ".030"]),
        ("yaw_75mm", ["--test-yaw", "--initial-cube-x", ".075", "--initial-cube-z", ".030"]),
        ("yaw_86mm", ["--test-yaw", "--initial-cube-x", ".086", "--initial-cube-z", ".030"]),
        ("yaw_home", ["--test-yaw"]),
    ],
    "roll": [
        ("R", ["--scramble", "R"]),
        ("three_move", ["--scramble", "U' R F'"]),
    ],
}


def checkpoint_list(run: Path) -> list[Path]:
  path = run / "checkpoints" if (run / "checkpoints").exists() else run
  if (path / "_METADATA").is_file():
    return [path]
  return sorted(p for p in path.iterdir() if p.name.isdecimal() and (p / "_METADATA").is_file())


def trial(directory: Path, label: str, policies: dict[str, Path], flags: list[str]) -> dict:
  inputs = list(BASE)
  for role, path in policies.items():
    inputs.extend([FLAGS[role], str(path)])
  log_path = directory / f"{label}.log"
  with log_path.open("x", encoding="utf-8") as log, redirect_stdout(log):
    passed = solve_sim.main(inputs + flags)
  log_text = log_path.read_text(encoding="utf-8")
  matches = list(VERIFIED.finditer(log_text))
  moves = int(matches[-1].group(1)) if matches else 0
  quarters = len(re.findall(r"Turn \d+/\d+ settled", log_text))
  landing = re.search(r"Yaw recovery (?:PASS|FAIL) x=([0-9.]+)", log_text)
  angle = re.search(r"YAW TIMEOUT \(closest error=([0-9.]+)", log_text)
  yaw_error = float(angle[1]) if angle else (0. if passed else 90.)
  yaw_gap = 3_000 * max(0., .082 - float(landing[1])) + yaw_error if landing else 0.
  outcome = dict(label=label, passed=passed, moves=moves, quarter_turns=quarters,
                 drop="DROPPED" in log_text, yaw_gap=yaw_gap)
  print(f"{label}: {'PASS' if passed else 'FAIL'}, moves={moves}, drop={outcome['drop']}", flush=True)
  return outcome


def score(results):
  return (
      sum(r["passed"] for r in results),
      -sum(r["drop"] for r in results),
      sum(r["moves"] for r in results),
      sum(r["quarter_turns"] for r in results),
      -sum(r["yaw_gap"] for r in results),
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for role in FLAGS:
    parser.add_argument(f"--{role}-run", type=Path, action="append",
                        help=f"Path to a {role} training run or numbered checkpoint")
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--composed", action="store_true",
                      help="Compare the two strongest candidates per role on held-out scrambles")
  args = parser.parse_args()
  out = args.output_dir
  out.mkdir(exist_ok=True, parents=True)
  ranked = {}
  for role in FLAGS:
    runs = getattr(args, f"{role}_run")
    candidates = [p for run in runs for p in checkpoint_list(run)] if runs else [REFERENCES[role]]
    if not candidates:
      parser.error(f"No complete checkpoints in {runs}")
    if args.composed and REFERENCES[role].resolve() not in {p.resolve() for p in candidates}:
      candidates.append(REFERENCES[role])
    records = []
    for index, checkpoint in enumerate(candidates):
      policies = {**REFERENCES, role: checkpoint}
      checks = [trial(out, f"{role}_{index}_{checkpoint.name}_{label}", policies, flags)
                for label, flags in DIAGNOSTICS[role]]
      records.append({"path": str(checkpoint), "checks": checks, "score": score(checks)})
    ranked[role] = sorted(
        records, key=lambda r: (r["score"], Path(r["path"]).name), reverse=True
    )
  combinations = []
  if args.composed:
    for index, choices in enumerate(product(*(ranked[role][:2] for role in FLAGS))):
      policies = {role: Path(r["path"]) for role, r in zip(FLAGS, choices)}
      checks = []
      for seed, stress in product((101, 102, 103), (False, True)):
        extra = ["--action-delay-steps", "1", "--physics-dr-seed", str(seed)] if stress else []
        checks.append(trial(out, f"composed_{index}_seed_{seed}_{'stress' if stress else 'nominal'}",
                            policies, ["--random_moves", "20", "--seed", str(seed)] + extra))
      combinations.append({
          "policies": {role: str(path) for role, path in policies.items()},
          "checks": checks,
          "score": score(checks),
      })
    combinations.sort(key=lambda row: row["score"], reverse=True)
  report = {"candidates": ranked, "composed": combinations}
  with (out / "checkpoint_validation.json").open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")


if __name__ == "__main__":
  main()
