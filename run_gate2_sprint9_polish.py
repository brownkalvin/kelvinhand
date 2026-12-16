"""Capture composed Roll starts and run the bounded Sprint 9 Roll warm-start."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import numpy as np

from gate2_sprint4_training import checkpoints
from run_gate2_benchmark import LOGS, ROOT, benchmark, read_progress, run_batch
from run_gate2_marathon import write
from run_gate2_marathon_recovery import GPU
from run_gate2_sprint9 import STATE, solver_flags


STAGE = LOGS / "gate2_sprint9_phase2"
COMMAND = "cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_sprint9_polish.py"
TIMESTEPS = 12_000_000


def record(status, step):
  content = STATE.read_text().split("\n## Phase 2 details\n", 1)[0].rstrip()
  content = re.sub(r"(\| 2 · Bounded Roll polish \| )\w+", rf"\g<1>{status}", content)
  content = content.split("\nNext step: Check the selected taxonomy", 1)[0].rstrip()
  previous = STATE.read_text().partition("\n## Phase 2 details\n")[2]
  write(STATE, f"{content}\n\n## Phase 2 details\n{previous}\n{step}\n")


def capture_bank(selected, bank):
  out = STAGE / "handoff_capture"
  (out / "batches").mkdir(parents=True, exist_ok=True)
  starts = out / "starts"
  flags = json.loads((Path(selected["output"]) / "settings.json").read_text())["solver_flags"]
  flags.extend(("--roll-handoff-dir", str(starts)))
  seeds = range(101, 121)
  manifest = json.dumps({"seeds": list(seeds), "solver_flags": flags}, indent=2) + "\n"
  manifest_file = out / "settings.json"
  if manifest_file.exists() and manifest_file.read_text() != manifest:
    raise RuntimeError(f"Capture settings differ in {manifest_file}")
  write(manifest_file, manifest)
  done = read_progress(out)
  remaining = [seed for seed in seeds if seed not in done]
  cpus = sorted(os.sched_getaffinity(0))[:10]
  with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
    for result in pool.map(lambda item: run_batch(out, [item[1]], flags, cpus[item[0] % len(cpus)]),
                           enumerate(remaining)):
      pass
  if set(read_progress(out)) != set(seeds):
    raise RuntimeError(f"Capture incomplete in {out}")
  samples = []
  for path in sorted(starts.glob("seed_*.npz")):
    with np.load(path) as sample:
      samples.append(dict(sample))
  fields = {field: np.concatenate([sample[field] for sample in samples]) for field in samples[0]}
  if not all(np.isfinite(value).all() for field, value in fields.items() if field != "source"):
    raise ValueError("Non-finite values in composed reset bank")
  if not {"yaw", "turn"}.issubset(fields["source"]):
    raise ValueError("Composed reset bank needs both Yaw and TurnU handoffs")
  temp_bank = bank.with_suffix(".tmp.npz")
  np.savez(temp_bank, **fields)
  temp_bank.replace(bank)


def train(roll, overrides):
  log = STAGE / "training.log"
  log_text = log.read_text() if log.exists() else ""
  runs = re.findall(r"^Logs are being stored in: (.*)$", log_text, re.M)
  if runs and "Done training." in log_text:
    return Path(runs[-1])
  resume = checkpoints(Path(runs[-1])) if runs else []
  if resume and int(resume[-1].name) >= TIMESTEPS:
    return Path(runs[-1])
  warm = resume[-1] if resume else roll
  remaining = TIMESTEPS - int(warm.name) if resume else TIMESTEPS
  if resume:
    log.rename(STAGE / f"training_through_{warm.name}.log")
  cmd = [sys.executable, "-u", "mujoco_playground/rss2025/learning/train_jax_ppo.py",
         "--env_name=AmazingHandCubeRoll90ZeroCam", "--impl=warp", "--domain_randomization",
         f"--num_timesteps={remaining}", "--num_evals=4", "--num_videos=0", "--deterministic_eval",
         "--learning_rate=4e-5", "--suffix=roll_stage3f_gentle_12m", f"--load_checkpoint_path={warm}",
         f"--playground_config_overrides={json.dumps(overrides)}"]
  record("IN_PROGRESS", f"Training log `{log}`. Command `{shlex.join(cmd)}`.\n\nResume command `{COMMAND}`.")
  with log.open("w") as stream:
    subprocess.run(cmd, cwd=ROOT, env=GPU, stdout=stream, stderr=subprocess.STDOUT, check=True)
  runs = re.findall(r"^Logs are being stored in: (.*)$", log.read_text(), re.M)
  return Path(runs[-1])


def main():
  selected = json.loads((LOGS / "gate2_sprint9_1a_roll360_guards" / "result.json").read_text())
  if not (14 <= selected["passed_seeds"] <= 16 and selected["drops"] == selected["retries"] == 0):
    raise RuntimeError("Selected Phase 1 result is outside the Phase 2 gate")
  STAGE.mkdir(exist_ok=True)
  result_path = STAGE / "decision.json"
  if result_path.exists():
    saved = json.loads(result_path.read_text())
    if saved.get("warp_njmax") == 512:
      print(result_path.read_text(), end="")
      return
  bank = STAGE / "composed_roll_reset_bank.npz"
  if not bank.exists():
    record("IN_PROGRESS", f"Capturing post-Yaw and post-TurnU Roll handoffs on distinct stress seeds 101–120.\n\nResume command `{COMMAND}`.")
    capture_bank(selected, bank)
  with np.load(bank) as data:
    sources, counts = np.unique(data["source"], return_counts=True)
  record("IN_PROGRESS", f"Captured `{bank}` with handoff counts {dict(zip(sources.tolist(), counts.tolist()))}.")
  turnu, yaw, roll = map(Path, selected["checkpoints"])
  overrides = {"spawn_table": str(bank), "max_action_delay": 2, "njmax": 180,
               "reward_config.scales.slice_twist": -24.5}
  run = train(roll, overrides)
  paths = sorted(set(checkpoints(run) + [p for old in STAGE.glob("training_through_*.log")
                    for source in re.findall(r"^Logs are being stored in: (.*)$", old.read_text(), re.M)
                    for p in checkpoints(Path(source))]))
  if not paths:
    raise RuntimeError(f"No complete checkpoints in {run}")
  metrics_path = STAGE / "warp_metrics_nj512.json"
  cmd = [sys.executable, "-u", "verify_phase4_roll.py", "--delayed-only", "--overrides",
         json.dumps({**overrides, "njmax": 512}), "--output", str(metrics_path)]
  for path in paths:
    cmd.extend(("--checkpoint", str(path)))
  record("IN_PROGRESS", f"Training completed in `{run}`. Delayed Warp command `{shlex.join(cmd)}`.")
  if not metrics_path.exists():
    warp_log = STAGE / "warp_nj512.log"
    with warp_log.open("w") as stream:
      result = subprocess.run(cmd, cwd=ROOT, env=GPU, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode not in (0, 1) or not metrics_path.exists():
      raise RuntimeError(f"Incomplete delayed Warp evaluation. See {warp_log}")
  rows = json.loads(metrics_path.read_text())
  if len(rows) != len(paths):
    raise RuntimeError(f"Incomplete results in {metrics_path}")
  qualified = sorted((row for row in rows if row["success"] >= 124 and row["drops"] == 0
                      and row["peak_twist_deg"] < 30),
                     key=lambda row: (-row["success"], row["peak_twist_deg"]))
  table = ["| Checkpoint | Passes | Drops | Peak twist |",
           "|---|---:|---:|---:|"]
  for row in rows:
    table.append(f"| `{row['checkpoint']}` | {row['success']}/{row['episodes']} | "
                 f"{row['drops']} | {row['peak_twist_deg']:.2f}° |")
  record("IN_PROGRESS", f"Delayed Warp results `{metrics_path}` with `njmax=512`. Training emitted "
         f"constraint-buffer overflow warnings at `njmax=180`. {len(qualified)} checkpoints met all three "
         "Warp criteria.\n\n" + "\n".join(table))
  panels = []
  for row in qualified[:2]:
    path = Path(row["checkpoint"])
    panel = benchmark(STAGE / f"{path.parents[1].name}_{path.name}", 20, 16, True,
                      (turnu, yaw, path), 3, 10, extra_flags=solver_flags(selected["config"]))
    panels.append(panel)
    record("IN_PROGRESS", f"Panel `{panel['output']}` scored {panel['passed_seeds']}/20, "
           f"{panel['drops']} drops and {panel['retries']} retries.")
  clean = [panel for panel in panels if panel["drops"] == panel["retries"] == 0]
  best = max([selected, *clean], key=lambda row: row["passed_seeds"])
  passed = best["passed_seeds"] >= 16
  decision = {"passed": passed, "selected": best, "panels": panels,
              "config": selected["config"], "warp_njmax": 512}
  report = (Path(best["output"]) / "taxonomy_report.md").read_text()
  next_step = "Next command `./run_gate2_final_evals.sh --sprint9`." if passed else "Next command: None under the Sprint 9 gate criteria."
  record("PASSED" if passed else "FAILED", f"Selected result {best['passed_seeds']}/20.\n\n"
         f"{report}\n{next_step}")
  write(result_path, json.dumps(decision, indent=2) + "\n")
  print(result_path.read_text(), end="")


if __name__ == "__main__":
  main()
