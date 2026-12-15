#!/usr/bin/env python3
"""Run 50-seed realistic-physics benchmark (20-move scrambles, --route-retries 0)."""

import argparse
import csv
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PYTHON = "/home/kelga/robotics/rl_env/bin/python"
SOLVE_SIM = "/home/kelga/robotics/solve_sim.py"

DEFAULT_ROLL_CKPT = (
    "/home/kelga/robotics/logs/"
    "AmazingHandCubeRoll90Real-20261215-095112-roll90Real_palmseat_25m/"
    "checkpoints/000013107200"
)
DEFAULT_YAW_CKPT = (
    "/home/kelga/robotics/logs/"
    "AmazingHandCubeFlipYawReal-20261214-184803-flipYawReal_dr_finetune_25m/"
    "checkpoints/000026214400"
)
DEFAULT_TURN_CKPT = (
    "/home/kelga/robotics/logs/"
    "AmazingHandCubeTurnUReal-20261214-182726-turnUReal_dr_finetune_25m/"
    "checkpoints/000026214400"
)

SUMMARY_RE = re.compile(r"(=== FULL SOLVE SUCCEEDED.*|=== SOLVE INCOMPLETE.*)")
STIME_RE = re.compile(r"in ([0-9.]+)s sim time")
TWIST_RE = re.compile(r"peak layer twist=([0-9.]+)")
DETENT_TWIST_RE = re.compile(r"Layer left its detent during [a-z]+: ([0-9.]+) deg")
ERR_RE = re.compile(
    r"DROPPED|TIMEOUT|off-seat|outside TurnU|left its detent|Detent slipped|"
    r"passed the intended detent|tilted during TurnU|lost its settled|Traceback|Error"
)


def parse_log(log_path: Path) -> dict:
  text = log_path.read_text(encoding="utf-8", errors="replace")
  lines = text.splitlines()

  summary = ""
  for line in lines:
    m = SUMMARY_RE.search(line)
    if m:
      summary = m.group(1).strip().replace(",", ";")

  stime = ""
  m_st = STIME_RE.search(summary)
  if m_st:
    stime = m_st.group(1)

  twists = [float(x) for x in TWIST_RE.findall(text)]
  twists += [float(x) for x in DETENT_TWIST_RE.findall(text)]
  peak_twist = f"{max(twists):.1f}" if twists else ""

  if "FULL SOLVE SUCCEEDED" in summary:
    status = "PASS"
    last_error = ""
  else:
    status = "FAIL"
    errs = [line.strip().replace(",", ";") for line in lines if ERR_RE.search(line)]
    last_error = errs[-1] if errs else ""

  return {
      "status": status,
      "sim_time": stime,
      "peak_twist_deg": peak_twist,
      "summary": summary,
      "last_error": last_error,
  }


def run_one_seed(
    seed: int,
    out_dir: Path,
    roll_ckpt: str,
    yaw_ckpt: str,
    turn_ckpt: str,
    gyro_hz: float | None,
    gyro_noise_deg: float | None,
) -> dict:
  log_path = out_dir / f"seed_{seed}.log"
  env = os.environ.copy()
  env["MUJOCO_GL"] = "egl"
  env["JAX_PLATFORMS"] = "cpu"
  env["JAX_SKIP_CUDA_CONSTRAINTS_CHECK"] = "1"
  env["OMP_NUM_THREADS"] = "4"
  env["OPENBLAS_NUM_THREADS"] = "4"
  env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"

  cmd = [
      PYTHON,
      "-u",
      SOLVE_SIM,
      "--random_moves",
      "20",
      "--seed",
      str(seed),
      "--route-retries",
      "0",
      "--no-video",
      "--reorient_ckpt",
      roll_ckpt,
      "--yaw_ckpt",
      yaw_ckpt,
      "--turnu_ckpt",
      turn_ckpt,
  ]
  if gyro_hz is not None:
    cmd += ["--gyro-hz", str(gyro_hz)]
  if gyro_noise_deg is not None:
    cmd += ["--gyro-noise-deg", str(gyro_noise_deg)]

  with log_path.open("w", encoding="utf-8") as f:
    proc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, text=True)

  parsed = parse_log(log_path)
  if proc.returncode != 0 and parsed["status"] == "PASS":
    parsed["status"] = "FAIL"
    parsed["last_error"] = f"Non-zero exit code {proc.returncode}"
  return {"seed": seed, **parsed}


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--out-dir", type=Path, default=Path("/home/kelga/robotics/logs/phase2_realistic_50"))
  parser.add_argument("--seeds", type=int, default=50)
  parser.add_argument("--workers", type=int, default=4)
  parser.add_argument("--label", type=str, default="REAL-50")
  parser.add_argument("--roll-ckpt", type=str, default=DEFAULT_ROLL_CKPT)
  parser.add_argument("--yaw-ckpt", type=str, default=DEFAULT_YAW_CKPT)
  parser.add_argument("--turn-ckpt", type=str, default=DEFAULT_TURN_CKPT)
  parser.add_argument("--gyro-hz", type=float, default=None)
  parser.add_argument("--gyro-noise-deg", type=float, default=None)
  args = parser.parse_args()

  args.out_dir.mkdir(parents=True, exist_ok=True)
  results = {}
  passed = 0
  completed = 0

  with ProcessPoolExecutor(max_workers=args.workers) as pool:
    futs = {
        pool.submit(
            run_one_seed,
            s,
            args.out_dir,
            args.roll_ckpt,
            args.yaw_ckpt,
            args.turn_ckpt,
            args.gyro_hz,
            args.gyro_noise_deg,
        ): s
        for s in range(1, args.seeds + 1)
    }
    for fut in as_completed(futs):
      res = fut.result()
      s = res["seed"]
      results[s] = res
      completed += 1
      if res["status"] == "PASS":
        passed += 1
      pt = res["peak_twist_deg"] or "N/A"
      err_part = f" | {res['last_error']}" if res["last_error"] else ""
      print(
          f"[{args.label} {completed:2d}/{args.seeds}] Seed {s:2d}: {res['status']:<4s} "
          f"(pass: {passed}/{completed}, max_twist={pt} deg) | {res['summary']}{err_part}",
          flush=True,
      )

  csv_path = args.out_dir / "summary.csv"
  with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["seed", "status", "sim_time", "peak_twist_deg", "summary", "last_error"])
    for s in range(1, args.seeds + 1):
      r = results[s]
      writer.writerow([s, r["status"], r["sim_time"], r["peak_twist_deg"], r["summary"], r["last_error"]])

  print(f"\nSaved {csv_path} ({passed}/{args.seeds} passed = {100.0 * passed / args.seeds:.1f}%)", flush=True)
  return 0


if __name__ == "__main__":
  sys.exit(main())
