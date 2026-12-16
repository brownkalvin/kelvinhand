"""Resumable Gate 2 Sprint 10 runner (Phase 1, Phase 2 njmax=512 Roll polish, Holdout 21-30, Full Gates)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

import numpy as np

from audit_benchmark import generate_report, load_rows
from gate2_sprint4_training import checkpoints
from run_gate2_benchmark import LOGS, ROOT, benchmark, read_progress, run_batch
from run_gate2_marathon import write
from run_gate2_marathon_recovery import GPU

STATE = LOGS / "gate2_sprint10_state.md"
BASE = LOGS / "gate2_sprint10"
BASELINE_DIR = LOGS / "gate2_sprint9_1a_roll360_guards"

TURNU_CKPT = str(LOGS / "AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640")
YAW_CKPT = str(LOGS / "AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640")
ROLL1_CKPT = str(ROOT / "kelvinhand/checkpoints/roll_phase4_stage3b/000011796480")
BANK_ORIG = ROOT / "mujoco_playground/rss2025/mujoco_playground/_src/manipulation/amazing_hand/roll90_reset_bank.npz"

BASE_CONFIG = {
    "--turnu-roll360-recovery": "on",
    "--swap-3yaw-route": "off",
    "--sprint9-roll360-guards": "on",
    "--sprint9-turnu-unstall": "off",
    "--sprint10-roll-entry-guards": "off",
    "--sprint10-turnu-unstall": "off",
}


def solver_flags(config):
  return tuple(part for item in config.items() for part in item)


def set_phase_status(phase, status, notes=""):
  content = re.sub(rf"^(\| {phase} · .*? \| )\w+( \|)$",
                   rf"\g<1>{status}\2", STATE.read_text(), flags=re.M)
  if notes:
    content = content.rstrip() + "\n\n" + notes.strip() + "\n"
  write(STATE, content)


def run_panel(output, checkpoints_tuple, config, goal=17):
  result_path = output / "result.json"
  if result_path.exists():
    saved = json.loads(result_path.read_text())
    if saved.get("config") == config and saved.get("checkpoints") == list(checkpoints_tuple):
      return saved
  row = benchmark(output, 20, goal, True, checkpoints_tuple, 3, 10,
                  extra_flags=solver_flags(config))
  row["config"] = config
  write(result_path, json.dumps(row, indent=2) + "\n")
  return row


def phase1():
  BASE.mkdir(exist_ok=True)
  path = BASE / "phase1.json"
  if path.exists():
    return json.loads(path.read_text())

  ckpts = (TURNU_CKPT, YAW_CKPT, ROLL1_CKPT)
  incumbent = {
      "passed_seeds": 14,
      "drops": 0,
      "retries": 0,
      "output": str(BASELINE_DIR),
      "config": dict(BASE_CONFIG),
      "checkpoints": list(ckpts),
  }
  history = []

  # Step 1A: Downward roll_action_scale sweep
  scale_results = {}
  best_scale_row = None
  for scale in ("0.35", "0.33", "0.31"):
    cfg = {**BASE_CONFIG, "--roll-action-scale": scale}
    out = LOGS / f"gate2_sprint10_1a_scale{scale.replace('.', '')}"
    row = run_panel(out, ckpts, cfg)
    scale_results[scale] = row
    accepted = (row["drops"] == 0 and row["retries"] == 0
                and row["passed_seeds"] > (best_scale_row["passed_seeds"] if best_scale_row else incumbent["passed_seeds"]))
    if accepted:
      best_scale_row = row
    history.append((f"1A (scale={scale})", row, accepted))

  if (scale_results["0.31"]["drops"] == 0 and scale_results["0.31"]["retries"] == 0
      and scale_results["0.31"]["passed_seeds"] > scale_results["0.33"]["passed_seeds"]):
    cfg = {**BASE_CONFIG, "--roll-action-scale": "0.29"}
    out = LOGS / "gate2_sprint10_1a_scale029"
    row = run_panel(out, ckpts, cfg)
    scale_results["0.29"] = row
    accepted = (row["drops"] == 0 and row["retries"] == 0
                and row["passed_seeds"] > (best_scale_row["passed_seeds"] if best_scale_row else incumbent["passed_seeds"]))
    if accepted:
      best_scale_row = row
    history.append(("1A (scale=0.29)", row, accepted))

  if best_scale_row is not None:
    incumbent = best_scale_row

  # Step 1B: Pre-Roll rear-palm + tightened/mid-Roll lateral guards
  cfg_1b = {**incumbent["config"], "--sprint10-roll-entry-guards": "on"}
  row_1b = run_panel(LOGS / "gate2_sprint10_1b_roll_guards", ckpts, cfg_1b)
  acc_1b = row_1b["drops"] == 0 and row_1b["retries"] == 0 and row_1b["passed_seeds"] > incumbent["passed_seeds"]
  if acc_1b:
    incumbent = row_1b
  history.append(("1B (roll-entry-guards)", row_1b, acc_1b))

  # Step 1C: High-threshold (90-step) TurnU detent-peak unstall
  cfg_1c = {**incumbent["config"], "--sprint10-turnu-unstall": "on"}
  row_1c = run_panel(LOGS / "gate2_sprint10_1c_turnu_unstall", ckpts, cfg_1c)
  acc_1c = row_1c["drops"] == 0 and row_1c["retries"] == 0 and row_1c["passed_seeds"] > incumbent["passed_seeds"]
  if acc_1c:
    incumbent = row_1c
  history.append(("1C (turnu-unstall-90)", row_1c, acc_1c))

  summary = {
      "winning_checkpoints": incumbent["checkpoints"],
      "winning_config": incumbent["config"],
      "winning_flags": list(solver_flags(incumbent["config"])),
      "best_score": incumbent["passed_seeds"],
      "drops": incumbent["drops"],
      "retries": incumbent["retries"],
      "winning_output": incumbent["output"],
      "qualified_skip_phase2": incumbent["passed_seeds"] >= 17 and incumbent["drops"] == 0 and incumbent["retries"] == 0,
      "history": [{"label": lbl, "passed": r["passed_seeds"], "drops": r["drops"], "retries": r["retries"],
                   "accepted": acc, "output": r["output"]} for lbl, r, acc in history],
  }
  write(path, json.dumps(summary, indent=2) + "\n")

  lines = [
      "## Phase 1 — Zero-Training Tuning & Guard Closure", "",
      "| Step | Passed | Drops | Retries | Kept? | Taxonomy |",
      "|---|---:|---:|---:|---|---|",
      f"| Sprint 9 Baseline (`0.375`) | 14/20 | 0 | 0 | Baseline | `{BASELINE_DIR}/taxonomy_report.md` |",
  ]
  for lbl, r, acc in history:
    lines.append(f"| {lbl} | {r['passed_seeds']}/20 | {r['drops']} | {r['retries']} | {acc} | `{r['output']}/taxonomy_report.md` |")
  lines += [
      "", f"**Phase 1 Winning Stack ({summary['best_score']}/20, {summary['drops']} drops, {summary['retries']} retries):**",
      f"- Flags: `{shlex.join(summary['winning_flags'])}`",
      f"- Taxonomy: `{summary['winning_output']}/taxonomy_report.md`", "",
      (Path(summary["winning_output"]) / "taxonomy_report.md").read_text().strip(),
  ]
  set_phase_status(1, "PASSED", "\n".join(lines))
  if summary["qualified_skip_phase2"]:
    set_phase_status(2, "SKIPPED", "Phase 1 reached >= 17/20 with 0 drops and 0 retries; skipping Phase 2 Roll polish.")
  print(json.dumps(summary, indent=2), flush=True)
  return summary


def capture_mixed_bank(p1, bank_path):
  stage = LOGS / "gate2_sprint10_phase2"
  out = stage / "handoff_capture"
  (out / "batches").mkdir(parents=True, exist_ok=True)
  starts = out / "starts"
  turnu, yaw, roll = p1["winning_checkpoints"]
  flags = [
      "--random_moves", "20", "--route-retries", "0", "--no-video",
      "--gyro-hz", "10", "--gyro-noise-deg", "3",
      "--turnu_ckpt", turnu, "--yaw_ckpt", yaw, "--reorient_ckpt", roll,
      "--action-delay-steps", "1", "--randomize-physics",
      "--inter-turn-relax-steps", "3",
      *p1["winning_flags"],
      "--roll-handoff-dir", str(starts),
  ]
  seeds = list(range(101, 141))
  done = read_progress(out)
  remaining = [s for s in seeds if s not in done]
  if remaining:
    cpus = sorted(os.sched_getaffinity(0))[:10]
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
      list(pool.map(lambda item: run_batch(out, [item[1]], flags, cpus[item[0] % len(cpus)]),
                    enumerate(remaining)))
  if set(read_progress(out)) != set(seeds):
    raise RuntimeError(f"Handoff capture incomplete in {out}")

  samples = []
  for p in sorted(starts.glob("seed_*.npz")):
    with np.load(p) as s:
      samples.append(dict(s))
  comp = {k: np.concatenate([s[k] for s in samples]) for k in samples[0]}
  n_comp = len(comp["pos3"])
  if not all(np.isfinite(v).all() for k, v in comp.items() if k != "source"):
    raise ValueError("Non-finite values in composed handoff bank")
  if not {"yaw", "turn"}.issubset(set(comp["source"].tolist())):
    raise ValueError("Composed bank missing yaw or turn handoffs")

  with np.load(BANK_ORIG) as orig:
    n_orig = len(orig["pos3"])
    rng = np.random.default_rng(42)
    idx = rng.choice(n_orig, size=n_comp, replace=(n_comp > n_orig))
    bank_part = {
        "qpos68": orig["qpos68"][idx].astype(np.float32),
        "ctrl8": orig["ctrl8"][idx].astype(np.float32),
        "pos3": orig["pos3"][idx].astype(np.float32),
        "cube_quat": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_comp, 1)),
        "hinge": np.zeros(n_comp, dtype=np.float32),
        "qvel": np.zeros((n_comp, 63), dtype=np.float32),
        "source": np.full(n_comp, "bank"),
    }
  mixed = {}
  for k in ("qpos68", "ctrl8", "pos3", "cube_quat", "hinge", "qvel"):
    mixed[k] = np.concatenate([comp[k].astype(np.float32), bank_part[k]], axis=0)
  mixed["source"] = np.concatenate([comp["source"], bank_part["source"]], axis=0)
  tmp = bank_path.with_suffix(".tmp.npz")
  np.savez(tmp, **mixed)
  tmp.replace(bank_path)
  vals, cnts = np.unique(mixed["source"], return_counts=True)
  return dict(zip(vals.tolist(), cnts.tolist()))


def phase2():
  BASE.mkdir(exist_ok=True)
  path = BASE / "phase2.json"
  if path.exists():
    return json.loads(path.read_text())
  p1 = phase1()
  if p1["qualified_skip_phase2"]:
    write(path, json.dumps(p1, indent=2) + "\n")
    return p1

  stage = LOGS / "gate2_sprint10_phase2"
  stage.mkdir(exist_ok=True)
  bank_path = stage / "composed_roll_reset_bank_400.npz"
  set_phase_status(2, "IN_PROGRESS",
                   "Capturing expanded 50/50 composed Roll handoff bank (`seeds 101-140`) and training `roll_stage3g_clean512_15m` (`njmax=512`, matched `action_scale`).\n"
                   "- Resume: `cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_sprint10.py phase2 2>&1 | tee logs/gate2_sprint10_phase2_driver.log`")
  if not bank_path.exists():
    counts = capture_mixed_bank(p1, bank_path)
  else:
    with np.load(bank_path) as d:
      vals, cnts = np.unique(d["source"], return_counts=True)
      counts = dict(zip(vals.tolist(), cnts.tolist()))

  matched_scale = float(p1["winning_config"].get("--roll-action-scale", "0.375"))
  overrides = {
      "spawn_table": str(bank_path),
      "max_action_delay": 2,
      "njmax": 512,
      "action_scale": matched_scale,
      "reward_config.scales.slice_twist": -24.5,
  }
  log = stage / "training.log"
  if not log.exists() or "Done training." not in log.read_text():
    if log.exists():
      log.rename(stage / f"interrupted_{log.stat().st_mtime_ns}.log")
    cmd = [
        sys.executable, "-u", "mujoco_playground/rss2025/learning/train_jax_ppo.py",
        "--env_name=AmazingHandCubeRoll90ZeroCam", "--impl=warp", "--domain_randomization",
        "--num_timesteps=15728640", "--num_evals=4", "--num_videos=0", "--deterministic_eval",
        "--learning_rate=3e-5", "--suffix=roll_stage3g_clean512_15m",
        f"--load_checkpoint_path={ROLL1_CKPT}",
        f"--playground_config_overrides={json.dumps(overrides)}",
    ]
    with log.open("w") as stream:
      subprocess.run(cmd, cwd=ROOT, env=GPU, stdout=stream, stderr=subprocess.STDOUT, check=True)

  log_text = log.read_text()
  overflow_count = len(re.findall(r"overflow|njmax", log_text, re.I))
  run_dir = Path(re.findall(r"^Logs are being stored in: (.*)$", log_text, re.M)[-1])
  ckpts = checkpoints(run_dir)
  warp_path = stage / "warp_metrics.json"
  if not warp_path.exists() or len(json.loads(warp_path.read_text())) != len(ckpts):
    cmd = [
        sys.executable, "-u", "verify_phase4_roll.py", "--delayed-only",
        "--overrides", json.dumps(overrides), "--output", str(warp_path),
    ]
    for p in ckpts:
      cmd.extend(("--checkpoint", str(p)))
    res = subprocess.run(cmd, cwd=ROOT, env=GPU, check=False)
    if res.returncode not in (0, 1) or not warp_path.exists():
      raise RuntimeError("Delayed Warp verification failed in Phase 2")
  wrows = json.loads(warp_path.read_text())
  for r in wrows:
    r["qualified"] = r["success"] >= 124 and r["drops"] == 0 and r["peak_twist_deg"] < 29.0
  write(warp_path, json.dumps(wrows, indent=2) + "\n")

  ranked = sorted(wrows, key=lambda r: (r["qualified"], r["success"], -r["peak_twist_deg"]), reverse=True)
  panels = []
  for r in ranked[:2]:
    ckpt_path = r["checkpoint"]
    out = stage / Path(ckpt_path).name
    row = run_panel(out, (TURNU_CKPT, YAW_CKPT, ckpt_path), p1["winning_config"], goal=17)
    panels.append({**row, "iso_qualified": r["qualified"], "iso_success": r["success"],
                   "iso_peak_twist_deg": r["peak_twist_deg"]})

  clean_panels = [p for p in panels if p["drops"] == 0 and p["retries"] == 0]
  best_new = max(clean_panels, key=lambda r: r["passed_seeds"]) if clean_panels else None
  if best_new is not None and best_new["passed_seeds"] > p1["best_score"]:
    winner_ckpts = best_new["checkpoints"]
    winner_score = best_new["passed_seeds"]
    winner_drops = best_new["drops"]
    winner_retries = best_new["retries"]
    winner_out = best_new["output"]
    kept_new_roll = True
  else:
    winner_ckpts = p1["winning_checkpoints"]
    winner_score = p1["best_score"]
    winner_drops = p1["drops"]
    winner_retries = p1["retries"]
    winner_out = p1["winning_output"]
    kept_new_roll = False

  summary = {
      "bank_counts": counts,
      "matched_action_scale": matched_scale,
      "training_overflow_mentions": overflow_count,
      "run_dir": str(run_dir),
      "isolated": wrows,
      "panels": panels,
      "kept_new_roll": kept_new_roll,
      "winning_checkpoints": winner_ckpts,
      "winning_config": p1["winning_config"],
      "winning_flags": p1["winning_flags"],
      "best_score": winner_score,
      "drops": winner_drops,
      "retries": winner_retries,
      "winning_output": winner_out,
      "qualified_for_holdout": winner_score >= 17 and winner_drops == 0 and winner_retries == 0,
  }
  write(path, json.dumps(summary, indent=2) + "\n")

  lines = [
      "## Phase 2 — Clean `njmax=512` + Matched-Scale Roll Polish (`roll_stage3g_clean512_15m`)", "",
      f"- Mixed bank `{bank_path}` counts: `{counts}`",
      f"- Matched `action_scale`: `{matched_scale}`, `njmax=512`, `overflow/njmax` log mentions: `{overflow_count}`",
      f"- Run dir: `{run_dir}`", "",
      "| Checkpoint | Delayed Warp | Drops | Peak Twist | Iso Gate (>=124, <29 deg) |",
      "|---|---:|---:|---:|---|",
  ]
  for r in wrows:
    lines.append(f"| `{Path(r['checkpoint']).name}` | {r['success']}/{r['episodes']} | {r['drops']} | {r['peak_twist_deg']:.2f}° | {r['qualified']} |")
  lines += ["", "| Composed Panel | Passed | Drops | Retries | Taxonomy |", "|---|---:|---:|---:|---|"]
  for p in panels:
    lines.append(f"| `{Path(p['output']).name}` | {p['passed_seeds']}/20 | {p['drops']} | {p['retries']} | `{p['output']}/taxonomy_report.md` |")
  lines += [
      "", f"**Selected after Phase 2:** {winner_score}/20, {winner_drops} drops, {winner_retries} retries (kept new Roll: `{kept_new_roll}`).",
      f"- Winning taxonomy: `{winner_out}/taxonomy_report.md`",
  ]
  set_phase_status(2, "PASSED", "\n".join(lines))
  print(json.dumps(summary, indent=2), flush=True)
  return summary


def current_winner():
  for name in ("phase3a.json", "phase2.json", "phase1.json"):
    p = BASE / name
    if p.exists():
      return json.loads(p.read_text())
  raise RuntimeError("No Phase 1/2/3A selection JSON found")


def holdout():
  BASE.mkdir(exist_ok=True)
  path = BASE / "holdout_10.json"
  if path.exists():
    return json.loads(path.read_text())
  w = current_winner()
  out = LOGS / "gate2_sprint10_holdout_10"
  (out / "batches").mkdir(parents=True, exist_ok=True)
  turnu, yaw, roll = w["winning_checkpoints"]
  flags = [
      "--random_moves", "20", "--route-retries", "0", "--no-video",
      "--gyro-hz", "10", "--gyro-noise-deg", "3",
      "--turnu_ckpt", turnu, "--yaw_ckpt", yaw, "--reorient_ckpt", roll,
      "--action-delay-steps", "1", "--randomize-physics",
      "--inter-turn-relax-steps", "3",
      *w["winning_flags"],
  ]
  seeds = list(range(21, 31))
  done = read_progress(out)
  missing = [s for s in seeds if s not in done]
  if missing:
    cpus = sorted(os.sched_getaffinity(0))[:10]
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
      list(pool.map(lambda item: run_batch(out, [item[1]], flags, cpus[item[0] % len(cpus)]),
                    enumerate(missing)))
  done = read_progress(out)
  if len(done) != 10:
    raise RuntimeError(f"Holdout incomplete: {len(done)}/10 in {out}")
  rows = []
  for s in seeds:
    row, log = done[s]
    rows.append(row)
    shutil.copyfile(log, out / log.name)
  tmp = out / "summary.csv.tmp"
  with tmp.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
  tmp.replace(out / "summary.csv")
  _, passed, _ = generate_report(out, "Gate 2 Sprint 10 Unseen Holdout (Seeds 21-30)", gate_goal=8, gate_seeds=10)
  drops = max(sum(int(r["drops"]) for r in rows), sum(r["dropped"] for r in load_rows(out)))
  retries = sum(int(r["retries"]) for r in rows)
  combined_passed = w["best_score"] + passed
  combined_drops = w["drops"] + drops
  combined_retries = w["retries"] + retries
  gate_ok = combined_passed >= 24 and w["best_score"] >= 16 and combined_drops == 0 and combined_retries == 0
  res = {
      "holdout_passed": passed,
      "holdout_total": 10,
      "holdout_drops": drops,
      "holdout_retries": retries,
      "combined_passed": combined_passed,
      "combined_total": 30,
      "combined_drops": combined_drops,
      "combined_retries": combined_retries,
      "passed": gate_ok,
      "output": str(out),
      "winning_checkpoints": w["winning_checkpoints"],
      "winning_flags": w["winning_flags"],
  }
  write(path, json.dumps(res, indent=2) + "\n")
  notes = (
      "## Step 3B — 10-Seed Unseen Holdout (`Seeds 21–30`)\n\n"
      f"- Holdout (`Seeds 21–30`): **{passed}/10**, {drops} drops, {retries} retries (`{out}/taxonomy_report.md`)\n"
      f"- Combined (`Seeds 1–30`): **{combined_passed}/30**, {combined_drops} drops, {combined_retries} retries "
      f"({'PASS >=24/30' if gate_ok else 'FAIL <24/30'})\n"
  )
  set_phase_status(3, "PASSED" if gate_ok else "FAILED", notes)
  print(json.dumps(res, indent=2), flush=True)
  return res


def full():
  w = current_winner()
  h = json.loads((BASE / "holdout_10.json").read_text())
  if not h["passed"]:
    raise RuntimeError("Sprint 10 stack has not cleared the 30-seed holdout gate")
  set_phase_status(4, "IN_PROGRESS",
                   "Running Phase 4 full exit gates (`phase3b_zerocam_50_v10` and `phase4_stress_100_v10`).\n"
                   "- Resume: `cd /home/kelga/robotics && ./run_gate2_final_evals.sh --sprint10`")
  plans = (
      ("phase3b_zerocam_50_v10", 50, 45, False),
      ("phase4_stress_100_v10", 100, 85, True),
  )
  rows = [
      benchmark(LOGS / name, size, goal, stress, w["winning_checkpoints"], 3, 10,
                extra_flags=tuple(w["winning_flags"]))
      for name, size, goal, stress in plans
  ]
  write(BASE / "full_gates.json", json.dumps(rows, indent=2) + "\n")
  passed = all(r["passed"] for r in rows)
  notes = "## Phase 4 — Full Exit Gates\n\n" + "\n".join(
      f"- `{Path(r['output']).name}`: **{r['passed_seeds']}/{r['total_seeds']}**, "
      f"{r['drops']} drops, {r['retries']} retries ({'PASS' if r['passed'] else 'FAIL'}). "
      f"Taxonomy: `{r['output']}/taxonomy_report.md`"
      for r in rows
  )
  set_phase_status(4, "IN_PROGRESS" if passed else "FAILED", notes)
  return passed


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("phase", choices=("phase1", "phase2", "holdout", "full"))
  cmd = parser.parse_args().phase
  if cmd == "full":
    raise SystemExit(0 if full() else 1)
  {"phase1": phase1, "phase2": phase2, "holdout": holdout}[cmd]()
