"""Stage 2D training, isolated validation, and composed check."""

import json
from pathlib import Path
import re
import subprocess
import sys

from run_gate2_benchmark import LOGS, ROOT, benchmark, primitive_stress
from run_gate2_marathon import TURN, rank, write
from run_gate2_marathon_recovery import GPU
from run_gate2_sprint4 import GUARD, STATE

COMMAND = "cd /home/kelga/robotics && ./rl_env/bin/python -u gate2_sprint4_training.py"


def record(phase, status, detail):
  content = STATE.read_text()
  content = re.sub(rf"^(\| {phase} · .*? \| )\w+( \|)$",
                   rf"\g<1>{status}\2", content, flags=re.M)
  write(STATE, content + "\n" + detail + "\n")


def train(output, env, suffix, warm, rate, overrides):
  output.mkdir(parents=True, exist_ok=True)
  log_path = output / "training.log"
  if not log_path.exists() or "Done training." not in log_path.read_text():
    if log_path.exists():
      log_path.rename(output / f"interrupted_{log_path.stat().st_mtime_ns}.log")
    command = [
        sys.executable, "mujoco_playground/rss2025/learning/train_jax_ppo.py",
        f"--env_name={env}", "--impl=warp", "--domain_randomization",
        f"--suffix={suffix}", "--num_timesteps=15000000",
        f"--learning_rate={rate}", "--num_evals=5", "--num_videos=0", "--deterministic_eval",
        f"--playground_config_overrides={json.dumps(overrides)}",
    ]
    if warm is not None:
      command.append(f"--load_checkpoint_path={warm}")
    print(f"Trainer log {log_path}", flush=True)
    with log_path.open("w") as log:
      subprocess.run(command, cwd=ROOT, env=GPU, stdout=log, stderr=subprocess.STDOUT, check=True)
  path, = re.findall(r"^Logs are being stored in: (.*)$", log_path.read_text(), re.M)
  return Path(path)


def checkpoints(run):
  return sorted(p for p in (run / "checkpoints").glob("[0-9]*")
                if (p / "commit_success.txt").is_file())


def phase2():
  done = LOGS / "gate2_sprint4_phase2_decision.json"
  if done.exists():
    return json.loads(done.read_text())
  first = json.loads((LOGS / "gate2_sprint4_phase1_decision.json").read_text())
  output = LOGS / "gate2_sprint4_phase2"
  record(2, "IN_PROGRESS", f"Phase 2 resume command `{COMMAND}`. Trainer log `{output}/training.log`.")
  overrides = {
      "spawn_table": "turn_u_sprint4_reset_bank.npz", "max_action_delay": 2,
      "wrist_x_min": .086, "reset_history_between_moves": True,
      "reward_config.scales.wrist_guard": -100.0, "reward_config.scales.wrist_progress": 150.0,
      "reward_config.scales.backward_drift": -5.0, "reward_config.scales.forward_completion": 30.0,
  }
  run = train(output, "AmazingHandCubeTurnUReal", "turnU_stage2d_15m",
              ROOT / TURN[0], .00012, overrides)
  paths = checkpoints(run)
  warp_path = run / "sprint4_warp.json"
  command = [sys.executable, "-u", "verify_gate2_turnu.py", "--delay", "2", "--output",
             str(warp_path), "--overrides", json.dumps(overrides), "--checkpoint", *map(str, paths)]
  result = subprocess.run(command, cwd=ROOT, env=GPU, check=False)
  if result.returncode not in (0, 1) or not warp_path.is_file():
    raise RuntimeError("TurnU isolated Warp evaluation did not complete")
  rows = json.loads(warp_path.read_text())
  for row in rows:
    row["cpu"] = primitive_stress(row["checkpoint"], 8)
    row["qualified"] = (row["success"] >= 122 and row["drops"] == 0
                        and (row["mean_quarter_turn_end_x"] or 0) >= .083
                        and row["cpu"]["passed_seeds"] >= 6 and row["cpu"]["drops"] == 0)
  write(run / "sprint4_isolated.json", json.dumps(rows, indent=2) + "\n")
  best = first["winner"]
  candidates = []
  ordered = sorted(rows, key=lambda r: (r["qualified"], r["cpu"]["passed_seeds"], r["success"]),
                   reverse=True)
  flags = (GUARD,) if first["seat_guard"] else ()
  for row in ordered[:2]:
    paths = [row["checkpoint"], *best["checkpoints"][1:]]
    trial = benchmark(output / Path(row["checkpoint"]).name, 20, 17, True, paths, 3, 10,
                      extra_flags=flags)
    candidates.append({**trial, "qualified": row["qualified"]})
  winner = max([best, *(x for x in candidates if x["qualified"])], key=rank)
  summary = {"winner": winner, "seat_guard": first["seat_guard"], "trials": candidates}
  write(done, json.dumps(summary, indent=2) + "\n")
  text = f"\n## Phase 2 results\n\nIsolated evidence `{run}/sprint4_isolated.json`.\n"
  for r in rows:
    text += (f"- `{r['checkpoint']}` {r['success']}/128 delayed Warp, {r['drops']} drops, "
             f"{r['mean_quarter_turn_end_x'] * 1000:.2f} mm mean quarter-turn finish, "
             f"{r['cpu']['passed_seeds']}/8 CPU.\n")
  for r in candidates:
    text += (f"- Composed {r['passed_seeds']}/20, drops {r['drops']}, retries {r['retries']}. "
             f"Taxonomy `{r['output']}/taxonomy_report.md`.\n")
  text += f"- Selected TurnU `{winner['checkpoints'][0]}`.\n"
  record(2, "PASSED" if any(r["qualified"] for r in rows) else "FAILED", text)
  return summary


if __name__ == "__main__":
  phase2()
