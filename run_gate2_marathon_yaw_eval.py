"""Apply the Stage 2D delayed-Warp and 75 mm CPU gates."""

import json
from pathlib import Path
import sys

from verify_gate2_sprint2_yaw import cpu_probes, warp_evaluator
from run_gate2_marathon import write

run = Path(sys.argv[1]).resolve()
output = run / "marathon_isolated.json"
rows = json.loads(output.read_text()) if output.exists() else []
complete = {row["checkpoint"] for row in rows}
measure = None
for checkpoint in sorted((run / "checkpoints").glob("[0-9]*")):
  if str(checkpoint) in complete or not (checkpoint / "commit_success.txt").is_file():
    continue
  if measure is None:
    measure = warp_evaluator(run)
  warp = measure(checkpoint)
  cpu = cpu_probes(checkpoint, run / "marathon_75mm" / checkpoint.name, depths=(75,))
  passes = (warp["seated_completions_per_episode"] >= 4.5
            and warp["drops"] / warp["episodes"] < .05
            and warp["slips"] / warp["episodes"] < .04 and cpu["passed"])
  row = {"checkpoint": str(checkpoint), "warp": warp, "cpu": cpu, "passed": passes}
  rows.append(row)
  write(output, json.dumps(rows, indent=2) + "\n")
  print(checkpoint.name, warp, cpu["scores"], "Stage 2D passed:", passes, flush=True)
