"""Run resumable, zero-retry composed benchmarks with the existing solver."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import groupby, product
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from audit_benchmark import generate_report, load_rows

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
PRIMITIVE_SOLVER_COMMIT = "8f0238e"
YAW = (
    "kelvinhand/checkpoints/yaw_phase4_stage2b/000015728640",
    "logs/AmazingHandCubeFlipYawReal-20261215-212546-yaw_stage2b_15m/checkpoints/000011796480",
)
ROLL = (
    "kelvinhand/checkpoints/roll_phase4_stage3b/000011796480",
    "logs/AmazingHandCubeRoll90ZeroCam-20261215-210019-roll_stage3b_15m/checkpoints/000015728640",
)


def read_progress(output):
  records = {}
  for path in sorted(output.glob("batches/*/summary.csv")):
    with path.open(newline="") as stream:
      for row in csv.DictReader(stream):
        seed = int(row["seed"])
        log = path.parent / f"seed_{seed}.log"
        if row["status"] in ("PASS", "FAIL") and row["drops"] and row["retries"] and log.is_file():
          records[seed] = row, log
  return records


def run_batch(output, seeds, flags, cpu):
  first, last = seeds[0], seeds[-1]
  directory = Path(tempfile.mkdtemp(prefix=f"{first:03d}_{last:03d}_", dir=output / "batches"))
  command = [
      "taskset", "-c", str(cpu), sys.executable, "-u", "solve_sim.py",
      "--benchmark-seeds", f"{first}-{last}", "--output-dir", str(directory),
      *flags,
  ]
  env = {**os.environ, "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
  with (directory / "driver.log").open("w") as stream:
    subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)


def primitive_stress(checkpoint, jobs):
  checkpoint = Path(checkpoint).resolve(strict=True)
  run_dir = checkpoint.parent
  if run_dir.name == "checkpoints":
    run_dir = run_dir.parent
  output = LOGS / "gate2_cpu_primitive" / PRIMITIVE_SOLVER_COMMIT / run_dir.name / checkpoint.name
  output.mkdir(parents=True, exist_ok=True)
  # Keep the historical gyro drift clock for comparison with the archived 2/8.
  solver = output / "probe_solver.py"
  solver.write_bytes(subprocess.check_output([
      "git", "-C", str(ROOT / "kelvinhand"), "show", f"{PRIMITIVE_SOLVER_COMMIT}:solve_sim.py",
  ]))
  cpus = sorted(os.sched_getaffinity(0))
  jobs = min(jobs, len(cpus))

  def run_seed(seed, cpu):
    delay = (seed - 101) % 3
    log = output / f"seed_{seed}.log"
    marker = re.compile(r"^TurnU chain (PASS|FAIL) x=([\d.]+) m, drops=(\d+)$", re.M)
    match = marker.search(log.read_text()) if log.exists() else None
    if match is None:
      command = [
          "taskset", "-c", str(cpu), sys.executable, "-u", str(solver),
          "--test-turn-chain", "2", "3", "--seed", str(seed), "--physics-dr-seed", str(seed),
          "--action-delay-steps", str(delay), "--gyro-hz", "10", "--gyro-noise-deg", "3",
          "--route-retries", "0", "--no-video", "--turn-final-min-x", "0.084",
          "--turnu_ckpt", str(checkpoint),
          "--yaw_ckpt", YAW[0], "--reorient_ckpt", ROLL[0],
      ]
      env = {**os.environ, "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
      with log.open("w") as stream:
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
      match = marker.search(log.read_text())
    if match is None:
      raise RuntimeError(f"No terminal result for seed {seed}. See {log}")
    return {
        "seed": seed, "delay": delay, "passed": match[1] == "PASS",
        "finish_x": float(match[2]), "drops": int(match[3]),
        "completed_turns": log.read_text().count(" settled at "),
    }

  with ThreadPoolExecutor(max_workers=jobs) as pool:
    futures = [pool.submit(run_seed, seed, cpus[i % jobs]) for i, seed in enumerate(range(101, 109))]
    rows = [future.result() for future in futures]
  passed = sum(row["passed"] for row in rows)
  drops = sum(row["drops"] for row in rows)
  result = {
      "checkpoint": str(checkpoint), "passed_seeds": passed, "total_seeds": len(rows),
      "drops": drops, "passed": passed >= 7 and drops == 0, "seeds": rows,
  }
  (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
  print(f"{checkpoint} CPU stress {passed}/8, drops={drops}", flush=True)
  return result


def benchmark(output, total, goal, stress, checkpoints, relax_steps, jobs, *, extra_flags=()):
  turnu, yaw, roll = [str(Path(path).resolve(strict=True)) for path in checkpoints]
  flags = [
      "--random_moves", "20", "--route-retries", "0", "--no-video",
      "--gyro-hz", "10", "--gyro-noise-deg", "3",
      "--turnu_ckpt", turnu, "--yaw_ckpt", yaw, "--reorient_ckpt", roll,
      "--action-delay-steps", str(int(stress)),
  ]
  if stress:
    flags.append("--randomize-physics")
  if relax_steps is not None:
    flags.extend(("--inter-turn-relax-steps", str(relax_steps)))
  flags.extend(extra_flags)
  (output / "batches").mkdir(parents=True, exist_ok=True)
  manifest = output / "settings.json"
  settings = {"solver_flags": flags, "seeds": total, "goal": goal}
  if manifest.exists() and json.loads(manifest.read_text()) != settings:
    raise ValueError(f"Benchmark settings differ from previous run in {output}")
  manifest.write_text(json.dumps(settings, indent=2) + "\n")
  cpus = sorted(os.sched_getaffinity(0))
  jobs = min(jobs, len(cpus))
  progress = read_progress(output)
  missing = [seed for seed in range(1, total + 1) if seed not in progress]
  batches = []
  chunk_size = max(1, (len(missing) + jobs - 1) // jobs)
  for _, group in groupby(enumerate(missing), key=lambda item: item[1] - item[0]):
    contiguous = [seed for _, seed in group]
    batches.extend(contiguous[i:i + chunk_size] for i in range(0, len(contiguous), chunk_size))
  with ThreadPoolExecutor(max_workers=jobs) as pool:
    pending = [
        pool.submit(run_batch, output, batch, flags, cpus[i % jobs])
        for i, batch in enumerate(batches)
    ]
    for result in pending:
      result.result()
  progress = read_progress(output)
  if len(progress) != total:
    raise RuntimeError(f"{len(progress)}/{total} seed results in {output}. See batches/*/driver.log.")
  rows = []
  for seed in range(1, total + 1):
    row, log = progress[seed]
    rows.append(row)
    shutil.copyfile(log, output / log.name)
  tmp_summary = output / "summary.csv.tmp"
  with tmp_summary.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
  tmp_summary.replace(output / "summary.csv")
  title = "Phase 4 hardware fidelity" if stress else "Phase 3b zero-camera"
  _, passed, _ = generate_report(output, title, gate_goal=goal, gate_seeds=total)
  drops = max(sum(int(row["drops"]) for row in rows),
              sum(row["dropped"] for row in load_rows(output)))
  retries = sum(int(row["retries"]) for row in rows)
  print(f"{output.name} {passed}/{total}, drops={drops}, retries={retries}", flush=True)
  return {
      "checkpoints": [turnu, yaw, roll], "passed_seeds": passed, "total_seeds": total,
      "drops": drops, "retries": retries, "passed": passed >= goal and drops == retries == 0,
      "inter_turn_relax_steps": relax_steps, "output": str(output),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("mode", choices=("primitive", "matrix", "subset", "final"))
  parser.add_argument("checkpoints", nargs="+")
  parser.add_argument("--jobs", type=int, default=6)
  parser.add_argument("--relax-steps", type=int, choices=(3, 4, 5))
  args = parser.parse_args()
  if args.mode == "primitive":
    if args.jobs < 1:
      parser.error("primitive requires at least one job")
    results = [primitive_stress(checkpoint, args.jobs) for checkpoint in args.checkpoints]
    return any(row["passed"] for row in results)
  expected = 2 if args.mode == "matrix" else 3
  if len(args.checkpoints) != expected or args.jobs < 1:
    parser.error(f"{args.mode} requires {expected} checkpoints and at least one job")
  if args.mode == "final":
    errors = []
    results = []
    for total, goal, stress, name in (
        (50, 45, False, "phase3b_zerocam_50_v3"),
        (100, 85, True, "phase4_stress_100_v3"),
    ):
      try:
        results.append(benchmark(
            LOGS / name, total, goal, stress, args.checkpoints, args.relax_steps, args.jobs,
        ))
      except (OSError, RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr, flush=True)
        errors.append(exc)
    return not errors and all(row["passed"] for row in results)
  if args.mode == "subset":
    output = LOGS / f"gate2_matrix_20_relax_{args.relax_steps}"
    return benchmark(output, 20, 17, True, args.checkpoints, args.relax_steps, args.jobs)["passed"]

  root = LOGS / "gate2_matrix_20"
  matrix = []
  for (u, turnu), (y, yaw), (r, roll) in product(
      enumerate(args.checkpoints, 1), enumerate(YAW, 1), enumerate(ROLL, 1),
  ):
    output = root / f"turnu_{u}_yaw_{y}_roll_{r}"
    result = benchmark(output, 20, 17, True, (turnu, yaw, roll), args.relax_steps, args.jobs)
    matrix.append(result)
    tmp = root / "matrix.json.tmp"
    tmp.write_text(json.dumps(matrix, indent=2) + "\n")
    tmp.replace(root / "matrix.json")
  return any(row["passed"] for row in matrix)


if __name__ == "__main__":
  raise SystemExit(0 if main() else 1)
