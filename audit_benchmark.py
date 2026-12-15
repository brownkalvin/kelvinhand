#!/usr/bin/env python3
"""Audit 50-seed realistic-physics benchmark logs and produce failure taxonomy."""

import argparse
import csv
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


MOVES_PASS_RE = re.compile(r"\((\d+)\s+moves\s+in", re.IGNORECASE)
MOVES_FAIL_RE = re.compile(r"\((\d+)/(\d+)\s+moves\s+verified", re.IGNORECASE)
ROUTE_RE = re.compile(r"\[Move\s+(\d+)\s+[^\]]+\]\s+Reorientation route:\s*(.*)")
FAIL_MOVE_RE = re.compile(r"\[Move\s+(\d+)\s+([^\]]+)\]\s+(.*)")
CUBE_POS_RE = re.compile(r"cube=(\[[^\]]+\])")
REL_MM_RE = re.compile(r"rel_mm=(\[[^\]]+\])")
XY_DZ_RE = re.compile(r"xy=([0-9.]+)\s*mm;\s*dz=([+-]?[0-9.]+)\s*mm")


def categorize_failure(err: str, log_text: str) -> str:
  e = err.lower()
  if "passed the intended detent" in e:
    return "TurnU detent crossing"
  if "left its detent" in e or "detent slipped" in e:
    return "Detent slip (>= 45 deg or wrong detent)"
  if "dropped" in e:
    return "Cube drop event"
  if "off-seat" in e or "outside turnu" in e or "tilted during turnu" in e or "lost its settled" in e:
    return "Off-seat / TurnU handoff rejection"
  if "turn u timeout" in e:
    return "TurnU execution timeout"
  if "roll timeout" in e:
    # Check if cube was below x=82mm (off-seat palm landing rejection during Roll settle)
    m = re.search(r"ROLL TIMEOUT.*cube=\[([0-9.-]+),\s*([0-9.-]+),\s*([0-9.-]+)\]", log_text)
    if m and float(m.group(1)) < 0.082:
      return "Roll timeout / off-seat landing (x < 82 mm)"
    return "Roll execution timeout"
  if "yaw timeout" in e:
    position = re.search(r"cube=\[([0-9.-]+),", e)
    angle = re.search(r"closest error=([0-9.]+) deg", e)
    if position:
      x = float(position[1])
      if x < 0.064:
        return "Yaw timeout in rear palm (x < 64 mm)"
      if x < 0.082 and angle and float(angle[1]) <= 20.0:
        return "Yaw reached angle tolerance with off-seat finish"
    return "Yaw execution timeout"
  if "traceback" in e or "error" in e:
    return "Runtime error / exception"
  return "Other / unknown"


def extract_failure_context(log_path: Path) -> Dict[str, str]:
  if not log_path.exists():
    return {"move_idx": "?", "move_str": "?", "route": "?", "pos_info": ""}
  text = log_path.read_text(encoding="utf-8", errors="replace")
  lines = text.splitlines()
  routes: Dict[str, str] = {}
  last_roll_turn_info = ""
  fail_move_idx = "?"
  fail_move_str = "?"
  pos_info = ""

  for line in lines:
    mr = ROUTE_RE.search(line)
    if mr:
      routes[mr.group(1)] = mr.group(2).strip()
    if "ROLL start:" in line or "TurnU start:" in line:
      last_roll_turn_info = line.strip()

  for line in reversed(lines):
    if any(k in line for k in (
        "DROPPED", "TIMEOUT", "off-seat", "outside TurnU",
        "left its detent", "Detent slipped", "passed the intended detent",
        "tilted during TurnU", "lost its settled",
    )):
      mf = FAIL_MOVE_RE.search(line)
      if mf:
        fail_move_idx = mf.group(1)
        fail_move_str = mf.group(2)
      mc = CUBE_POS_RE.search(line)
      mxy = XY_DZ_RE.search(line.replace(",", ";"))
      if mc:
        pos_info = f"cube={mc.group(1)}"
      elif mxy:
        pos_info = f"xy={mxy.group(1)} mm, dz={mxy.group(2)} mm"
      elif last_roll_turn_info:
        mr2 = REL_MM_RE.search(last_roll_turn_info)
        if mr2:
          pos_info = f"last_rel_mm={mr2.group(1)}"
      break

  return {
      "move_idx": fail_move_idx,
      "move_str": fail_move_str,
      "route": routes.get(fail_move_idx, "already up / N/A"),
      "pos_info": pos_info,
  }


def load_rows(out_dir: Path) -> List[Dict]:
  csv_path = out_dir / "summary.csv"
  rows = []
  with csv_path.open("r", newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
      seed = int(r["seed"])
      status = r["status"].strip().upper()
      sim_time = float(r["sim_time"]) if r["sim_time"] else None
      peak_twist = float(r["peak_twist_deg"]) if r["peak_twist_deg"] else None
      summary = r["summary"].strip()
      last_err = r["last_error"].strip()
      mp = MOVES_PASS_RE.search(summary)
      mf = MOVES_FAIL_RE.search(summary)
      moves_done = int(mp.group(1)) if mp else (int(mf.group(1)) if mf else 0)
      moves_total = int(mp.group(1)) if mp else (int(mf.group(2)) if mf else 0)
      log_path = out_dir / f"seed_{seed}.log"
      log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
      rows.append({
          "seed": seed,
          "status": status,
          "sim_time": sim_time,
          "peak_twist": peak_twist,
          "summary": summary,
          "last_error": last_err,
          "moves_done": moves_done,
          "moves_total": moves_total,
          "log_path": log_path,
          "log_text": log_text,
          "dropped": ("DROPPED" in log_text) or ("1 drops at stop" in summary),
          "retries": int(r.get("retries") or 0),
      })
  return rows


def generate_report(out_dir: Path, title: str, *, gate_goal: int = 40,
                    gate_seeds: int = 50) -> Tuple[str, int, int]:
  rows = load_rows(out_dir)
  total = len(rows)
  passed = [r for r in rows if r["status"] == "PASS"]
  failed = [r for r in rows if r["status"] != "PASS"]

  pass_times = [r["sim_time"] for r in passed if r["sim_time"] is not None]
  pass_moves = [r["moves_done"] for r in passed]
  pass_twists = [r["peak_twist"] for r in passed if r["peak_twist"] is not None]
  all_twists = [r["peak_twist"] for r in rows if r["peak_twist"] is not None]
  drop_seeds = [r["seed"] for r in rows if r["dropped"]]

  lines: List[str] = []
  lines.append(f"# {title}")
  lines.append("")
  lines.append("## Summary Metrics")
  lines.append(f"- **Total Seeds**: {total}")
  lines.append(f"- **PASS / FAIL**: {len(passed)} PASS / {len(failed)} FAIL ({100.0 * len(passed) / max(1, total):.1f}%)")
  gate_passed = (
      sorted(row["seed"] for row in rows) == list(range(1, gate_seeds + 1))
      and len(passed) >= gate_goal and not drop_seeds
      and all(row["status"] != "ERROR" and row["retries"] == 0 for row in rows)
  )
  lines.append(f"- **Exit Gate (>= {gate_goal}/{gate_seeds})**: {'PASS' if gate_passed else 'FAIL'}")
  lines.append(f"- **Cube Drop Events**: {len(drop_seeds)} (seeds: {drop_seeds or 'None'})")
  lines.append(f"- **Route Retries**: {sum(row['retries'] for row in rows)}")
  if pass_times:
    lines.append(
        f"- **Sim Time (PASS)**: mean={statistics.mean(pass_times):.2f}s | "
        f"median={statistics.median(pass_times):.2f}s | "
        f"min={min(pass_times):.2f}s | max={max(pass_times):.2f}s"
    )
  if pass_moves:
    lines.append(
        f"- **Kociemba Moves (PASS)**: mean={statistics.mean(pass_moves):.1f} | "
        f"min={min(pass_moves)} | max={max(pass_moves)}"
    )
  if pass_twists:
    lines.append(
        f"- **Peak Layer Twist (PASS)**: mean={statistics.mean(pass_twists):.1f} deg | "
        f"max={max(pass_twists):.1f} deg"
    )
  if all_twists:
    lines.append(
        f"- **Peak Layer Twist (ALL)**: mean={statistics.mean(all_twists):.1f} deg | "
        f"max={max(all_twists):.1f} deg"
    )

  lines.append("")
  lines.append("## Failure Taxonomy")
  if not failed:
    lines.append("No failures observed across all seeds.")
  else:
    cat_counts = Counter()
    cat_seeds: Dict[str, List[int]] = defaultdict(list)
    fail_details = []
    for r in failed:
      cat = categorize_failure(r["last_error"], r["log_text"])
      cat_counts[cat] += 1
      cat_seeds[cat].append(r["seed"])
      ctx = extract_failure_context(r["log_path"])
      fail_details.append((r, cat, ctx))

    lines.append("| Failure Category | Count | Share of Fails | Seeds |")
    lines.append("|---|---:|---:|---|")
    for cat, cnt in cat_counts.most_common():
      seeds_str = ", ".join(str(s) for s in cat_seeds[cat])
      lines.append(f"| {cat} | {cnt} | {100.0 * cnt / len(failed):.1f}% | {seeds_str} |")

    lines.append("")
    lines.append("## Per-Seed Failure Details")
    lines.append("| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |")
    lines.append("|---:|---:|---|---|---|---:|---|")
    for r, cat, ctx in fail_details:
      pt = f"{r['peak_twist']:.1f} deg" if r["peak_twist"] is not None else "N/A"
      lines.append(
          f"| {r['seed']} | {r['moves_done']}/{r['moves_total']} | "
          f"Move {ctx['move_idx']} {ctx['move_str']} | `{ctx['route']}` | "
          f"{cat} | {pt} | {ctx['pos_info']} — {r['last_error']} |"
      )

  report = "\n".join(lines) + "\n"
  report_path = out_dir / "taxonomy_report.md"
  report_path.write_text(report, encoding="utf-8")
  return report, len(passed), total


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--out-dir", type=Path, required=True)
  parser.add_argument("--title", type=str, default="Realistic 50-Seed Benchmark Audit")
  parser.add_argument("--gate-goal", type=int, default=40)
  parser.add_argument("--gate-seeds", type=int, default=50)
  args = parser.parse_args()
  report, _, _ = generate_report(args.out_dir, args.title,
                                 gate_goal=args.gate_goal, gate_seeds=args.gate_seeds)
  print(report)


if __name__ == "__main__":
  main()
