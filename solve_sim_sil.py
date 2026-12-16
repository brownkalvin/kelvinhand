"""20 Hz camera-and-Hall software-in-the-loop Rubik's Cube supervisor."""

import argparse
from collections import deque
from contextlib import redirect_stdout
import csv
import json
from hashlib import sha256
from functools import lru_cache
from itertools import product
from pathlib import Path
import traceback
import tempfile
from time import perf_counter_ns
from typing import Dict, List, Tuple

import kociemba
import mediapy as media
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from kelvinhand.deploy.numpy_policy import NumpyPolicy
from kelvinhand.deploy import sil_hardware as hardware


# Standard right-handed Rubik's Cube frame: U=+Z, R=+Y, F=+X, D=-Z, L=-Y, B=-X
FACE_NORMALS: Dict[str, Tuple[int, int, int]] = {
    "U": (0, 0, 1),
    "R": (0, 1, 0),
    "F": (1, 0, 0),
    "D": (0, 0, -1),
    "L": (0, -1, 0),
    "B": (-1, 0, 0),
}
NORMAL_TO_FACE = {v: k for k, v in FACE_NORMALS.items()}

FACE_RGBA: Dict[str, np.ndarray] = {
    "U": np.array([0.95, 0.95, 0.95, 1.0], dtype=np.float32),  # White
    "D": np.array([0.95, 0.85, 0.05, 1.0], dtype=np.float32),  # Yellow
    "R": np.array([0.82, 0.08, 0.08, 1.0], dtype=np.float32),  # Red
    "L": np.array([0.95, 0.42, 0.05, 1.0], dtype=np.float32),  # Orange
    "F": np.array([0.05, 0.62, 0.20, 1.0], dtype=np.float32),  # Green
    "B": np.array([0.05, 0.25, 0.78, 1.0], dtype=np.float32),  # Blue
}

# Reading order (right_vec, down_vec) for Kociemba facelets (left->right, top->bottom)
FACE_AXES = {
    "U": ((0, 1, 0), (1, 0, 0)),
    "R": ((-1, 0, 0), (0, 0, -1)),
    "F": ((0, 1, 0), (0, 0, -1)),
    "D": ((0, 1, 0), (-1, 0, 0)),
    "L": ((1, 0, 0), (0, 0, -1)),
    "B": ((0, -1, 0), (0, 0, -1)),
}


def build_cube_rotations() -> List[np.ndarray]:
  """Return all 24 proper (det=+1) 90-degree integer rotation matrices."""
  rots = []
  axes = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
  for a in axes:
    for b in axes:
      if np.dot(a, b) != 0:
        continue
      c = tuple(int(v) for v in np.cross(a, b))
      R = np.array([a, b, c], dtype=np.int32).T
      if int(round(np.linalg.det(R))) == 1:
        rots.append(R)
  assert len(rots) == 24
  return rots


CUBE_ROTS = build_cube_rotations()
RX_CW_90 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.int32)
RZ_CCW_90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32)
RZ_CW_90 = RZ_CCW_90.T.copy()
ORIENTATION_ACTIONS = {"roll": RX_CW_90, "yaw": RZ_CCW_90, "yaw_neg": RZ_CW_90}
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "kelvinhand" / "deploy" / "models"
QUARTER_TURN = np.pi / 2.0
DETENT_BOUNDARY = QUARTER_TURN / 2.0
DETENT_SETTLE_ANGLE = 0.045
DETENT_SETTLE_SPEED = 0.35
ROLL_SETTLE_MIN_X = 0.082  # Roll90Real's wrist_x_min minus its 2 mm settle allowance.
YAW_ROLL_HANDOFF_MIN_X = 0.068  # Allow Yaw->Roll handoff; Roll walks cube forward to >= 84 mm.
ROLL_OPEN_CTRL = np.array([-0.85, 0.85] * 4, dtype=np.float64)
ROLL_SETTLE_MIN_Y = -0.0015
ROLL_SETTLE_MAX_Y_OFFSET = 0.005
ROLL_SETTLE_MAX_Z = 0.034
ROLL_SETTLE_Z_TIMEOUT_STEPS = 140
ROLL_LATE_SETTLE_STEPS = 100
ROLL_LATE_SETTLE_ANGLE = np.deg2rad(4.5)
YAW_LATE_SETTLE_STEPS = 160
YAW_LATE_SETTLE_ANGLE = np.deg2rad(5.2)
TURN_HOLD_STEPS = 12
TURN_HOLD_COOLDOWN_DEFAULT = 8


def plan_reorientation(face_normal: Tuple[int, int, int], prefer: str = "roll",
                       allow_yaw_neg: bool = False) -> Tuple[str, ...]:
  """Find a shortest sequence of enabled reorientations that raises the face."""
  order = sorted((name for name in ORIENTATION_ACTIONS if allow_yaw_neg or name != "yaw_neg"),
                 key=lambda name: name != prefer)
  queue = deque([(face_normal, ())])
  seen = {face_normal}
  while queue:
    normal, actions = queue.popleft()
    if normal == FACE_NORMALS["U"]:
      return actions
    for name in order:
      rotation = ORIENTATION_ACTIONS[name]
      new_normal = tuple(int(value) for value in rotation @ normal)
      if new_normal not in seen:
        seen.add(new_normal)
        queue.append((new_normal, (*actions, name)))
  raise ValueError(f"Cannot plan a reorientation for face normal {face_normal}")


def reorientation_routes(face_normal: Tuple[int, int, int], prefer: str = "roll",
                         allow_yaw_neg: bool = False):
  """Try the shortest route first, then alternate routes (prioritizing different first steps)."""
  actions = tuple(name for name in ORIENTATION_ACTIONS if allow_yaw_neg or name != "yaw_neg")
  shortest = plan_reorientation(face_normal, prefer, allow_yaw_neg)
  yield shortest
  first_act = shortest[0] if shortest else None
  diff_first, same_first = [], []
  max_len = max(len(shortest) + 2, 5)
  for length in range(len(shortest), max_len + 1):
    for route in product(actions, repeat=length):
      if route == shortest:
        continue
      normal = face_normal
      for action in route:
        normal = tuple(ORIENTATION_ACTIONS[action] @ normal)
      if normal == FACE_NORMALS["U"]:
        if first_act is not None and route and route[0] != first_act:
          diff_first.append(route)
        else:
          same_first.append(route)
  yield from diff_first
  yield from same_first


def mat_to_quat(R: np.ndarray) -> np.ndarray:
  q = np.zeros(4, dtype=np.float64)
  mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).ravel())
  if q[0] < 0:
    q = -q
  return q


def quat_to_mat(q: np.ndarray) -> np.ndarray:
  M = np.zeros(9, dtype=np.float64)
  mujoco.mju_quat2Mat(M, np.asarray(q, dtype=np.float64))
  return M.reshape(3, 3)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
  out = np.zeros(4, dtype=np.float64)
  mujoco.mju_mulQuat(out, np.asarray(q1, dtype=np.float64), np.asarray(q2, dtype=np.float64))
  return out


def quat_inv(q: np.ndarray) -> np.ndarray:
  out = np.zeros(4, dtype=np.float64)
  mujoco.mju_negQuat(out, np.asarray(q, dtype=np.float64))
  return out


def quat_angle_err(q1: np.ndarray, q2: np.ndarray) -> float:
  qd = quat_mul(q1, quat_inv(q2))
  qd = qd / (np.linalg.norm(qd) + 1e-12)
  return float(2.0 * np.arcsin(np.clip(np.linalg.norm(qd[1:]), 0.0, 1.0)))


def nearest_cube_rot(R_world: np.ndarray) -> np.ndarray:
  best_R, best_tr = CUBE_ROTS[0], -1e9
  for R in CUBE_ROTS:
    tr = float(np.trace(R.T @ R_world))
    if tr > best_tr:
      best_tr = tr
      best_R = R
  return best_R


class RubiksCube3D:
  """54-sticker physical Rubik's Cube state in the MuJoCo cube body frame."""

  def __init__(self):
    self.stickers: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int]], str] = {}
    for face, normal in FACE_NORMALS.items():
      nx, ny, nz = normal
      for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
          for iz in (-1, 0, 1):
            if (nx != 0 and ix == nx) or (ny != 0 and iy == ny) or (nz != 0 and iz == nz):
              self.stickers[((ix, iy, iz), normal)] = face
    assert len(self.stickers) == 54

  def rotate_whole(self, R: np.ndarray) -> None:
    """Apply an exact 90-deg integer rotation R to all 54 stickers."""
    new_s = {}
    for (pos, norm), col in self.stickers.items():
      np_pos = tuple(int(v) for v in (R @ np.array(pos, dtype=np.int32)))
      np_norm = tuple(int(v) for v in (R @ np.array(norm, dtype=np.int32)))
      new_s[(np_pos, np_norm)] = col
    self.stickers = new_s

  def turn_top_ccw90(self, times: int = 1) -> None:
    """Apply +90 deg (CCW looking from +Z) turn to the physical z==+1 slice."""
    for _ in range(times % 4):
      new_s = {}
      for (pos, norm), col in self.stickers.items():
        if pos[2] == 1:
          np_pos = (-pos[1], pos[0], pos[2])
          np_norm = (-norm[1], norm[0], norm[2])
          new_s[(np_pos, np_norm)] = col
        else:
          new_s[(pos, norm)] = col
      self.stickers = new_s

  def find_face_normal(self, face_color: str) -> Tuple[int, int, int]:
    """Return which physical body normal currently holds the center of `face_color`."""
    for normal in FACE_NORMALS.values():
      if self.stickers[(normal, normal)] == face_color:
        return normal
    raise ValueError(f"Center sticker for {face_color} not found")

  def apply_face_move_symbolic(self, move: str) -> None:
    """Apply a standard Kociemba move (e.g. R, U', F2) relative to current center colors."""
    if move[:1] not in FACE_NORMALS or move[1:] not in ("", "'", "2"):
      raise ValueError(f"Invalid cube move {move!r}")
    face_col = move[0]
    suffix = move[1:] if len(move) > 1 else ""
    # CCW count matching CW=3, 2=2, '=1
    n_ccw = 3 if suffix == "" else (2 if suffix == "2" else 1)
    # Bring target face to +Z, turn +Z CCW, then rotate back
    cur_norm = self.find_face_normal(face_col)
    R_to_top = next(R for R in CUBE_ROTS if tuple(int(v) for v in (R @ cur_norm)) == (0, 0, 1))
    self.rotate_whole(R_to_top)
    self.turn_top_ccw90(n_ccw)
    self.rotate_whole(R_to_top.T)

  def to_kociemba_string(self) -> str:
    """Export 54-char Kociemba string using current physical centers as URFDLB."""
    color_to_curr_face = {}
    for f, n in FACE_NORMALS.items():
      color_to_curr_face[self.stickers[(n, n)]] = f

    chars = []
    for f in ("U", "R", "F", "D", "L", "B"):
      n = np.array(FACE_NORMALS[f], dtype=np.int32)
      r_vec = np.array(FACE_AXES[f][0], dtype=np.int32)
      d_vec = np.array(FACE_AXES[f][1], dtype=np.int32)
      for row in (-1, 0, 1):
        for col in (-1, 0, 1):
          pos = tuple(int(v) for v in (n + row * d_vec + col * r_vec))
          col_char = self.stickers[(pos, tuple(int(v) for v in n))]
          chars.append(color_to_curr_face[col_char])
    return "".join(chars)

  def is_solved(self) -> bool:
    for f, n in FACE_NORMALS.items():
      center_col = self.stickers[(n, n)]
      for (pos, norm), col in self.stickers.items():
        if norm == n and col != center_col:
          return False
    return True


def verify_cube_math() -> None:
  c = RubiksCube3D()
  assert c.is_solved()
  scramble = ["R", "U", "F'", "D2", "L", "B'"]
  for mv in scramble:
    c.apply_face_move_symbolic(mv)
  assert not c.is_solved()
  sol = kociemba.solve(c.to_kociemba_string()).split()
  plan = [
      (
          c.stickers[(FACE_NORMALS[mv[0]], FACE_NORMALS[mv[0]])],
          3 if len(mv) == 1 else (2 if mv[1:] == "2" else 1),
      )
      for mv in sol
  ]
  for target_color, n_ccw in plan:
    cur_norm = c.find_face_normal(target_color)
    for action in plan_reorientation(cur_norm):
      c.rotate_whole(ORIENTATION_ACTIONS[action])
    assert c.find_face_normal(target_color) == FACE_NORMALS["U"]
    c.turn_top_ccw90(n_ccw)
  assert c.is_solved(), "Kociemba plan did not solve the symbolic cube"


def build_sticker_geom_map(m: mujoco.MjModel) -> Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int]], int]:
  c_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
  l_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube_layer")
  step = 0.018667
  st_off = 0.0090
  gmap = {}
  for g in range(m.ngeom):
    if m.geom_bodyid[g] not in (c_bid, l_bid):
      continue
    if m.geom_group[g] != 2 or min(m.geom_size[g]) >= 0.001:
      continue
    p = m.geom_pos[g]
    axis = int(np.argmin(m.geom_size[g]))
    sign = 1 if p[axis] > 0 else -1
    norm = [0, 0, 0]
    norm[axis] = sign
    norm_t = tuple(norm)
    c_pos = p - st_off * np.array(norm, dtype=np.float64)
    idx = tuple(int(np.clip(round(c_pos[i] / step), -1, 1)) for i in range(3))
    gmap[(idx, norm_t)] = g
  assert len(gmap) == 54, f"Expected 54 sticker geoms, mapped {len(gmap)}"
  return gmap


def sync_mujoco_stickers(m: mujoco.MjModel, gmap: dict, cube: RubiksCube3D) -> None:
  for key, gid in gmap.items():
    m.geom_rgba[gid] = FACE_RGBA[cube.stickers[key]]


@lru_cache(maxsize=8)
def load_numpy_policy(path):
  return NumpyPolicy(path.resolve(strict=True))


def stamp_hud(frame: np.ndarray, line1: str, line2: str) -> np.ndarray:
  img = Image.fromarray(frame)
  draw = ImageDraw.Draw(img, "RGBA")
  draw.rectangle([(0, 0), (img.width, 66)], fill=(15, 18, 24, 226))
  font = ImageFont.load_default(size=18)
  draw.text((12, 8), line1, fill=(255, 255, 255, 255), font=font)
  draw.text((12, 36), line2, fill=(130, 235, 160, 255), font=font)
  return np.asarray(img)


def write_rollout(model, sticker_ids, trace, out: Path) -> int:
  """Render the selected continuous trajectory and stream it into an MP4."""
  height, width = 720, 960
  model.vis.global_.offwidth = width
  model.vis.global_.offheight = height
  model.vis.quality.shadowsize = 2048
  model.geom_rgba[model.geom_bodyid == model.body("goal").id, 3] = 0.0
  data = mujoco.MjData(model)
  camera = mujoco.MjvCamera()
  camera.lookat[:] = [0.083, 0.0, 0.04]
  camera.distance = 0.43
  # Match the off-side three-quarter view of the yaw and reorientation rollouts.
  camera.azimuth = model.vis.global_.azimuth
  camera.elevation = model.vis.global_.elevation
  options = mujoco.MjvOption()
  options.geomgroup[3:] = 0

  out.parent.mkdir(parents=True, exist_ok=True)
  frame_count = 0
  with tempfile.TemporaryDirectory(dir=out.parent) as temp_dir:
    temporary = Path(temp_dir) / out.name
    with mujoco.Renderer(model, height=height, width=width) as renderer:
      with media.VideoWriter(temporary, (height, width), fps=20, ffmpeg_args=["-movflags", "+faststart"]) as writer:
        for qpos, sticker_colors, heading, detail, repetitions in trace:
          data.qpos[:] = qpos
          model.geom_rgba[sticker_ids] = sticker_colors
          mujoco.mj_forward(model, data)
          renderer.update_scene(data, camera=camera, scene_option=options)
          frame = stamp_hud(renderer.render(), heading, detail)
          for _ in range(repetitions):
            writer.add_image(frame)
          frame_count += repetitions
    temporary.replace(out)
  return frame_count


def switch(value: str) -> bool:
  if value.lower() in ("true", "on", "1"):
    return True
  if value.lower() in ("false", "off", "0"):
    return False
  raise argparse.ArgumentTypeError("Expected on/off or true/false")


def seed_range(value: str) -> tuple[int, ...]:
  try:
    first, last = map(int, value.split("-"))
  except ValueError as exc:
    raise argparse.ArgumentTypeError("Expected an inclusive range such as 1-50") from exc
  if not 0 <= first <= last:
    raise argparse.ArgumentTypeError("Seed range must be nonnegative and ascending")
  return tuple(range(first, last + 1))


def model_paths(args):
  def preferred(new, legacy):
    return MODEL_DIR / (new if (MODEL_DIR / new).exists() else legacy)

  paths = {
      "roll": args.reorient_ckpt or MODEL_DIR / "roll_54d.npz",
      "yaw": args.yaw_ckpt or preferred("yaw_54d.npz", "yaw_pos_54d.npz"),
      "turn": args.turnu_ckpt or preferred("turn_u_pos_54d.npz", "turn_u_54d.npz"),
  }
  negative = args.turnu_neg_ckpt or MODEL_DIR / "turn_u_neg_54d.npz"
  if not args.sprint7_uncurl and (args.turnu_neg_ckpt or negative.exists()):
    paths["turn_neg"] = negative
  if args.yaw_neg_ckpt:
    paths["yaw_neg"] = args.yaw_neg_ckpt
  return paths


def run_benchmark(argv, args):
  from audit_benchmark import generate_report

  out = args.output_dir
  out.mkdir(parents=True, exist_ok=True)
  summary = out / "summary.csv"
  settings = out / "settings.json"
  models = model_paths(args).values()
  manifest = {
      "options": vars(args),
      "models": {str(path.resolve()): sha256(path.read_bytes()).hexdigest() for path in models},
  }
  manifest_text = json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n"
  if settings.exists() and settings.read_text() != manifest_text:
    raise RuntimeError(f"SIL configuration differs from the saved run in {out}")
  settings.write_text(manifest_text)
  fields = (
      "seed", "status", "sim_time", "peak_twist_deg", "summary", "last_error",
      "drops", "retries", "action_delay_steps", "physics_dr_seed",
      "inference_count", "inference_ns",
  )
  rows = []
  for seed in args.benchmark_seeds:
    result = out / f"seed_{seed}.json"
    log_path = out / f"seed_{seed}.log"
    if result.exists() and log_path.exists():
      row = json.loads(result.read_text())
      if row["status"] in ("PASS", "FAIL"):
        rows.append(row)
        continue
    row = dict.fromkeys(fields, "")
    row.update(seed=seed, status="ERROR", inference_count=0, inference_ns=0,
               action_delay_steps=args.action_delay_steps,
               physics_dr_seed=(args.physics_dr_seed + seed if args.physics_dr_seed is not None else seed))
    temp_log = log_path.with_suffix(".log.tmp")
    with temp_log.open("w", buffering=1) as log, redirect_stdout(log):
      try:
        main(argv, case=row)
      except Exception as exc:
        row["last_error"] = str(exc)
        traceback.print_exc(file=log)
    if row["status"] == "FAIL":
      for line in reversed(temp_log.read_text().splitlines()):
        if "[Move " in line:
          row["last_error"] = line.strip()
          break
    temp_log.replace(log_path)
    temporary = result.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(row) + "\n")
    temporary.replace(result)
    rows.append(row)
    print(f"Seed {seed}: {row['status']} | {row['summary'] or row['last_error']}", flush=True)
  temporary_summary = summary.with_suffix(".csv.tmp")
  with temporary_summary.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
  temporary_summary.replace(summary)
  expected = 50
  goal = 42
  _, passed, total = generate_report(
      out, "20 Hz webcam and BLE software-in-the-loop",
      gate_goal=goal, gate_seeds=expected,
  )
  count = sum(row.get("inference_count", 0) for row in rows)
  duration = sum(row.get("inference_ns", 0) for row in rows)
  mean_ms = duration / (count * 1e6) if count else None
  passed_gate = (args.benchmark_seeds == tuple(range(1, expected + 1))
                 and passed >= goal and total == expected
                 and all(row["drops"] == 0 and row["retries"] == 0 for row in rows)
                 and mean_ms is not None and mean_ms < 1.0)
  metrics = {"passed": passed_gate, "solves": passed, "seeds": total, "mean_cpu_ms": mean_ms,
             "inference_calls": count, "drop_seeds": sum(row["drops"] == 1 for row in rows),
             "retries": sum(row["retries"] or 0 for row in rows)}
  (out / "sil_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
  with (out / "taxonomy_report.md").open("a") as stream:
    stream.write(f"\nMean actor latency {mean_ms} ms over {count} calls. "
                 f"SIL gate {'PASS' if passed_gate else 'FAIL'}.\n")
  return passed_gate


def main(argv=None, *, case=None):
  parser = argparse.ArgumentParser()
  parser.add_argument("--scramble", type=str, default="U' R F'", help="Space-separated scramble moves")
  parser.add_argument("--random_moves", "--scramble-moves", type=int, default=None,
                      help="Generate a random N-move scramble (default 20 for benchmarks)")
  parser.add_argument("--benchmark-seeds", type=seed_range, help="Inclusive seed range, e.g. 1-50")
  parser.add_argument("--output-dir", type=Path, help="Directory for benchmark logs and report")
  parser.add_argument("--action-delay-steps", type=int, choices=range(hardware.QUEUE_DEPTH), default=0)
  parser.add_argument("--physics-dr-seed", type=int, help="Seed for hardware physics sampling")
  parser.add_argument("--randomize-physics", nargs="?", const=True, default=False, type=switch,
                      help="Randomize hardware physics with a distinct sample for every solve seed")
  parser.add_argument("--phase4-sensors", action="store_true",
                      help="Apply the training sensor model to Roll, Yaw, and TurnU")
  parser.add_argument("--hardware-controls", action="store_true",
                      help="Apply nominal hardware torque and command slew limits")
  parser.add_argument("--initial-cube-x", type=float, help="Manual cube start x in meters for recovery checks")
  parser.add_argument("--initial-cube-z", type=float, help="Manual cube start z in meters for recovery checks")
  parser.add_argument("--test-yaw", action="store_true",
                      help="Run one Yaw primitive and require it to finish seated")
  parser.add_argument("--test-turn-chain", type=int, choices=(1, 2, 3), nargs="+",
                      help="Check TurnU groups consecutively without resetting the physics")
  parser.add_argument("--test-chain", choices=("yaw", "roll", "u", "u2", "u3"), nargs="+",
                      help="Check a sequence such as yaw u roll without resetting the physics")
  parser.add_argument("--turn-final-min-x", type=float,
                      help="Require this x position after every completed TurnU quarter turn")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--initial-orientation", type=int, choices=range(len(CUBE_ROTS)), default=0,
                      help="Initial whole-cube orientation index, with 0 as the identity")
  parser.add_argument("--k_detent", type=float, default=0.006, help="GAN i4 Leap magnet strength (N*m)")
  parser.add_argument("--roll-action-scale", type=float,
                      help="Override the Roll motor-target increment scale for every handoff")
  parser.add_argument("--turn-seat-xy-mm", type=float, help="Max XY offset (mm) from palm before TurnU; <=0 disables seat gate")
  parser.add_argument("--roll-relax-steps", type=int, help="20Hz steps to ease fingers toward home pose before ROLL")
  parser.add_argument("--yaw-relax-steps", type=int, help="20Hz steps to ease fingers toward home pose before YAW")
  parser.add_argument("--yaw-relax-alpha", type=float, help="Blend fraction toward home_ctrl before YAW (0..1)")
  parser.add_argument("--inter-yaw-relax-alpha", type=float, default=0.25,
                      help="Blend fraction toward home_ctrl for consecutive yaw->yaw transitions (0..1)")
  parser.add_argument("--yaw-relax-mode", choices=("always", "non_yaw", "after_turn"), default="non_yaw",
                      help="When to apply pre-YAW relax in multi-step routes")
  parser.add_argument("--turn-relax-steps", type=int,
                      help="Override the number of 20Hz steps to ease fingers toward home before TurnU")
  parser.add_argument("--turn-relax-alpha", type=float, help="Blend fraction toward home_ctrl before TurnU (0..1)")
  parser.add_argument("--turn-thumb-ctrl", type=float, nargs=2, default=None,
                      help="Target (m1, m2) for thumb f4 during supportive cradle blend before TurnU")
  parser.add_argument("--turn-thumb-alpha", type=float, default=-1.0,
                      help="If >=0, override blend alpha for thumb f4 during pre-TurnU relax")
  parser.add_argument("--inter-turn-relax-steps", type=int,
                      help="20Hz steps for partial joint de-saturation between consecutive TurnU turns")
  parser.add_argument("--inter-turn-relax-alpha", type=float, default=0.50,
                      help="Blend fraction toward home_ctrl between consecutive TurnU turns (0..1)")
  parser.add_argument("--desat-threshold", type=float, default=1.25,
                      help="If >0, inter-turn desat only eases joints exceeding |ctrl| > threshold toward +/-threshold")
  parser.add_argument("--inter-turn-reset-hist", action="store_true",
                      help="Reset TurnU qpos_hist/act_hist after inter-turn de-saturation")
  parser.add_argument("--turn-hold-cooldown", type=int, default=TURN_HOLD_COOLDOWN_DEFAULT,
                      help="Cooldown steps after a passive detent hold before re-holding")
  parser.add_argument("--turn-settle-steps", type=int,
                      help="20Hz steps to hold half the current finger targets before TurnU")
  parser.add_argument("--turn-seat-min-dz-mm", type=float, help="Min Z offset (mm) relative to palm before TurnU")
  parser.add_argument("--flip_tol_deg", type=float, default=20.0, help="Roll/yaw settling tolerance (deg)")
  parser.add_argument("--max_flip_steps", type=int, default=320, help="Max 20Hz steps per flip (16s)")
  parser.add_argument("--max_turn_steps", type=int, default=200, help="Max 20Hz steps per +90 turn (10s)")
  parser.add_argument("--demo-physics", nargs="?", const=True, default=False, type=switch,
                      help="Reproduce the archived solver with per-skill physics")
  parser.add_argument("--route-retries", type=int, default=0, help="Snapshot-based route retries for --demo-physics")
  parser.add_argument("--prefer-reorientation", choices=ORIENTATION_ACTIONS,
                      help="Preferred skill when there are equally short routes")
  parser.add_argument("--out", type=Path, help="Output MP4 path")
  parser.add_argument("--no-video", action="store_true", help="Run physics without rendering")
  parser.add_argument("--reorient_ckpt", type=Path, help="Override the roll checkpoint")
  parser.add_argument("--yaw-neg-ckpt", type=Path, help="Enable the negative Yaw checkpoint")
  parser.add_argument("--test-yaw-neg", action="store_true", help="Test isolated negative Yaw recovery")
  parser.add_argument("--yaw_ckpt", type=Path, help="Override the yaw checkpoint for the selected physics")
  parser.add_argument("--turnu-neg-ckpt", type=Path, help="Clockwise actor for three-positive-turn moves")
  parser.add_argument("--sprint7-uncurl", action="store_true")
  parser.add_argument("--turnu-roll360-recovery", nargs="?", const=True, default=False, type=switch)
  parser.add_argument("--sprint9-roll360-guards", nargs="?", const=True, default=False, type=switch)
  parser.add_argument("--hw-closed-loop-recovery", nargs="?", const=True, default=False, type=switch)
  parser.add_argument("--robot-cost-kociemba", nargs="?", const=True, default=False, type=switch)
  parser.add_argument("--turnu-yaw-reseat", choices=("off",), default="off")
  parser.add_argument("--limit-yaw-routes", choices=("off",), default="off")
  parser.add_argument("--turnu_ckpt", type=Path, help="Override the TurnU checkpoint")
  parser.add_argument("--gyro-hz", type=float, default=10.0,
                      help="BLE smart-cube gyro update frequency in Hz (default 10 Hz)")
  parser.add_argument("--gyro-noise-deg", type=float, default=0.0,
                      help="Simulated BLE gyro 3D angular noise std in deg (plus slow yaw drift when > 0)")
  args = parser.parse_args(argv)
  if args.sprint7_uncurl and (args.turnu_neg_ckpt or args.yaw_neg_ckpt):
    parser.error("Sprint 7 SIL uses the three incumbent skill directions")
  if args.demo_physics or args.route_retries:
    parser.error("SIL requires realistic physics and zero route retries")
  if args.benchmark_seeds and (not args.randomize_physics or args.action_delay_steps != 1
                               or args.gyro_hz != 10 or args.gyro_noise_deg != 3
                               or (not (args.sprint7_uncurl or args.turnu_roll360_recovery or args.hw_closed_loop_recovery)
                                   and "turn_neg" not in model_paths(args))):
    parser.error("SIL benchmarks require the selected policy stack, per-seed DR, one-step delay, and 10 Hz / 3° gyro")
  hardware_physics = args.physics_dr_seed is not None or args.randomize_physics
  if args.physics_dr_seed is not None and args.physics_dr_seed < 0:
    parser.error("--physics-dr-seed must be nonnegative")
  if args.random_moves is not None and args.random_moves < 0:
    parser.error("--scramble-moves must be nonnegative")
  if ((args.benchmark_seeds or hardware_physics or args.action_delay_steps or args.hardware_controls)
      and (args.demo_physics or args.route_retries != 0)):
    parser.error("Benchmarks and hardware evaluations require realistic physics and zero retries")
  primitive_checks = (args.test_yaw, args.test_yaw_neg, args.test_turn_chain, args.test_chain)
  primitive_check = any(primitive_checks)
  if (args.test_yaw_neg or args.prefer_reorientation == "yaw_neg") and not args.yaw_neg_ckpt:
    parser.error("Negative Yaw requires --yaw-neg-ckpt")
  if args.demo_physics and args.yaw_neg_ckpt:
    parser.error("Negative Yaw requires realistic physics")
  if sum(map(bool, primitive_checks)) > 1:
    parser.error("Select a single primitive check")
  if args.benchmark_seeds and (primitive_check
                               or args.initial_cube_x is not None or args.initial_cube_z is not None):
    parser.error("Manual primitive checks cannot be used in a benchmark")
  if args.benchmark_seeds and args.output_dir is None:
    parser.error("--benchmark-seeds requires --output-dir")
  if args.benchmark_seeds and case is None:
    return run_benchmark(argv, args)
  if case is not None:
    args.seed = case["seed"]
    args.no_video = True
    args.physics_dr_seed = case["physics_dr_seed"] if hardware_physics else None
  if args.random_moves is None:
    args.random_moves = 20 if args.benchmark_seeds else 0
  hardware_sensors = args.phase4_sensors or hardware_physics or args.benchmark_seeds is not None
  use_hardware_controls = (
      hardware_physics or args.action_delay_steps > 0 or args.hardware_controls
      or args.benchmark_seeds is not None
  )
  # Preserve the grip left by the previous skill for the realistic handoff.
  if args.turn_seat_xy_mm is None:
    args.turn_seat_xy_mm = 12.0 if args.demo_physics else 16.0
  user_set_roll_relax_steps = args.roll_relax_steps is not None
  if args.roll_relax_steps is None:
    args.roll_relax_steps = 10 if args.demo_physics else 0
  if args.yaw_relax_steps is None:
    args.yaw_relax_steps = 10 if args.demo_physics else 5
  if args.yaw_relax_alpha is None:
    args.yaw_relax_alpha = 1.0 if args.demo_physics else 0.60
  user_set_turn_relax_steps = args.turn_relax_steps is not None
  user_set_turn_relax_alpha = args.turn_relax_alpha is not None
  user_set_turn_thumb_ctrl = args.turn_thumb_ctrl is not None
  if args.turn_relax_steps is None:
    args.turn_relax_steps = 10 if args.demo_physics else 2
  if args.turn_relax_alpha is None:
    args.turn_relax_alpha = 1.0 if args.demo_physics else 0.50
  if args.turn_thumb_ctrl is None:
    args.turn_thumb_ctrl = [0.25, -0.55]
  if args.inter_turn_relax_steps is None:
    args.inter_turn_relax_steps = 0 if args.demo_physics else 3
  if args.turn_settle_steps is None:
    args.turn_settle_steps = 10 if args.demo_physics else 0
  if args.turn_seat_min_dz_mm is None:
    # A flat split cube can rest at z=28.5 mm below the 45 mm grasp site.
    args.turn_seat_min_dz_mm = -16.0 if args.demo_physics else -17.5
  if args.prefer_reorientation is None:
    args.prefer_reorientation = "roll" if args.demo_physics else "yaw"
  if not 0.0 < args.flip_tol_deg < 45.0:
    parser.error("--flip_tol_deg must be greater than 0 and less than 45")
  if args.route_retries < 0:
    parser.error("--route-retries must be nonnegative")
  if min(args.roll_relax_steps, args.yaw_relax_steps, args.turn_relax_steps,
         args.inter_turn_relax_steps, args.turn_settle_steps, args.turn_hold_cooldown) < 0:
    parser.error("Relax, settle, and cooldown steps must be nonnegative")
  if not (0.0 <= args.yaw_relax_alpha <= 1.0 and 0.0 <= args.inter_yaw_relax_alpha <= 1.0
          and 0.0 <= args.turn_relax_alpha <= 1.0 and 0.0 <= args.inter_turn_relax_alpha <= 1.0):
    parser.error("Relax alpha values must be in [0, 1]")
  if args.k_detent <= 0.0:
    parser.error("--k_detent must be positive")
  if args.roll_action_scale is not None and not 0.0 < args.roll_action_scale <= 0.5:
    parser.error("--roll-action-scale must be greater than 0 and at most 0.5")
  if args.gyro_hz <= 0.0:
    parser.error("--gyro-hz must be positive")
  if args.gyro_noise_deg < 0.0:
    parser.error("--gyro-noise-deg must be nonnegative")
  if args.out is None:
    name = "solve_3turn_demo_replay.mp4" if args.demo_physics else "solve_realistic.mp4"
    args.out = ROOT / "logs" / name

  verify_cube_math()

  # Build scramble
  if args.random_moves > 0:
    rng_np = np.random.default_rng(args.seed)
    faces = ["U", "R", "F", "D", "L", "B"]
    suffixes = ["", "'", "2"]
    scramble = []
    while len(scramble) < args.random_moves:
      f = str(rng_np.choice(faces))
      if scramble and scramble[-1][0] == f:
        continue
      scramble.append(f + str(rng_np.choice(suffixes)))
  else:
    scramble = args.scramble.strip().split()

  cube = RubiksCube3D()
  try:
    for mv in scramble:
      cube.apply_face_move_symbolic(mv)
  except ValueError as exc:
    parser.error(str(exc))
  cube.rotate_whole(CUBE_ROTS[args.initial_orientation])

  # Solve via Kociemba
  koci_str = cube.to_kociemba_string()
  raw_solution = [] if cube.is_solved() else kociemba.solve(koci_str).split()
  # Record each move by its center-sticker color so it stays invariant as the cube flips in hand
  move_plan = []
  for mv in raw_solution:
    face_color = cube.stickers[(FACE_NORMALS[mv[0]], FACE_NORMALS[mv[0]])]
    suffix = mv[1:] if len(mv) > 1 else ""
    n_ccw = 3 if suffix == "" else (2 if suffix == "2" else 1)
    move_plan.append((mv, face_color, n_ccw))

  print(f"Scramble ({len(scramble)}): {' '.join(scramble)}")
  if args.initial_orientation:
    print(f"Initial orientation: {args.initial_orientation} (whole cube rotated at setup)")
  print(f"Kociemba ({len(raw_solution)}): {' '.join(raw_solution)}")

  # Load MuJoCo scene
  xml_path = hardware.ROOT_PATH / "xmls/scene_mjx_rubiks_U.xml"
  if args.demo_physics:
    spec = mujoco.MjSpec.from_file(xml_path.as_posix())
    spec.body("cube").add_geom(
        name="whole_cube_collision", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.028] * 3, mass=0.0, group=3, contype=1, conaffinity=2,
        condim=3, friction=[0.30, 0.05, 0.0001],
    )
    spec.add_equality(
        name="lock_top_layer", type=mujoco.mjtEq.mjEQ_JOINT,
        objtype=mujoco.mjtObj.mjOBJ_JOINT, name1="layer_hinge",
        data=[0.0] * mujoco.mjNEQDATA, active=False, solref=[0.01, 1.0],
    )
    m = spec.compile()
  else:
    m = mujoco.MjModel.from_xml_path(xml_path.as_posix())

  m.opt.ccd_iterations = 10
  d = mujoco.MjData(m)
  gmap = build_sticker_geom_map(m)
  mujoco.mj_resetDataKeyframe(m, d, 0)
  sync_mujoco_stickers(m, gmap, cube)
  hand_qids = np.array([m.jnt_qposadr[m.joint(n).id] for n in hardware.JOINT_NAMES])
  c_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
  c_qadr, c_dadr = int(m.jnt_qposadr[c_jid]), int(m.jnt_dofadr[c_jid])
  u_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "layer_hinge")
  u_qadr, u_dadr = int(m.jnt_qposadr[u_jid]), int(m.jnt_dofadr[u_jid])
  if not args.demo_physics:
    for name in ("cube", "cube_layer_geom"):
      m.geom(name).friction[:2] = (0.35, 0.05)
    m.dof_frictionloss[u_dadr] = 0.001
    m.opt.iterations = 20
    m.opt.ls_iterations = 20
  if use_hardware_controls:
    hardware.configure_nominal(m)
  if hardware_physics:
    dr_seed = args.seed if args.physics_dr_seed is None else args.physics_dr_seed
    args.k_detent = hardware.randomize_cpu(m, np.random.default_rng(dr_seed))
    mujoco.mj_setConst(m, d)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    print(f"Hardware DR seed={dr_seed}, friction={m.geom('cube').friction[0]:.4f}, "
          f"mass={m.body_mass[m.body('cube').id] + m.body_mass[m.body('cube_layer').id]:.4f} kg")
  if args.initial_cube_x is not None:
    d.qpos[c_qadr] = args.initial_cube_x
  if args.initial_cube_z is not None:
    d.qpos[c_qadr + 2] = args.initial_cube_z
  mujoco.mj_forward(m, d)
  if not args.demo_physics:
    print(f"Physics: one split cube, free layer hinge, k_detent={args.k_detent:.6f} N*m, "
          f"control delay={args.action_delay_steps} steps, "
          f"servo limits={'on' if use_hardware_controls else 'legacy'}, continuous execution")
    if use_hardware_controls:
      fmin = float(m.actuator_forcerange[:, 0].min())
      fmax = float(m.actuator_forcerange[:, 1].max())
      print(f"Servo controls: slew=SCS0009, forcerange=[{fmin:.3f}, {fmax:.3f}] N*m, "
            f"delay buffer={args.action_delay_steps}")
  requested_ctrl = d.ctrl.copy() if use_hardware_controls else d.ctrl
  target_buffer = np.tile(requested_ctrl, (hardware.QUEUE_DEPTH, 1))
  palm_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")
  cube_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "cube_center")
  roll_pos_adr = int(m.sensor("cube_position").adr[0])
  roll_quat_adr = int(m.sensor("cube_orientation").adr[0])
  lowers = m.actuator_ctrlrange[:, 0].copy()
  uppers = m.actuator_ctrlrange[:, 1].copy()
  if args.demo_physics:
    hinge_lock = m.equality("lock_top_layer").id
    whole_cube = m.geom("whole_cube_collision").id
    split_cube = [m.geom(name).id for name in ("cube", "cube_layer_geom")]
    middle_fingers = [m.geom(f"f{i}_mid_col").id for i in range(1, 5)]
    default_contype = m.geom_contype.copy()
    default_conaffinity = m.geom_conaffinity.copy()

  policies = {name: load_numpy_policy(path) for name, path in model_paths(args).items()}
  for name, policy in policies.items():
    policy(np.zeros(54, dtype=np.float32))
    print(f"Loaded {name} NumPy actor (54 inputs)")
  flip_sdim = 54
  flip_hlen = 3
  if not user_set_roll_relax_steps:
    args.roll_relax_steps = 5
  if not user_set_turn_relax_steps:
    args.turn_relax_steps = 4
  if not user_set_turn_relax_alpha:
    args.turn_relax_alpha = 0.80
  if not user_set_turn_thumb_ctrl:
    args.turn_thumb_ctrl = [0.50, -0.20]
  inference_count = inference_ns = 0

  def infer(name, observation):
    nonlocal inference_count, inference_ns
    start = perf_counter_ns()
    action = policies[name](observation)
    inference_ns += perf_counter_ns() - start
    inference_count += 1
    return np.asarray(action, dtype=np.float64)

  sticker_ids = np.array(list(gmap.values()))
  trace = []
  total_steps = 0
  dropped = False
  last_skill = "init"
  sensor_rng = np.random.default_rng(args.seed + 10007)
  camera = hardware.DelayedPalmCamera(d.site_xpos[cube_sid][:2], args.seed + 32003)
  hall = hardware.HallTurnEvent()
  gyro_period = max(1, int(round(20.0 / args.gyro_hz)))
  yaw_drift_rad = 0.0
  skill_start_time = 0.0
  yaw_drift_rate = sensor_rng.uniform(-hardware.GYRO_DRIFT_RAD_S, hardware.GYRO_DRIFT_RAD_S) if hardware_sensors else 0.0
  max_cardinal_twist = 0.0
  turning_range = (0.0, 0.0)

  def encoder_sample(hand_q):
    return hand_q + sensor_rng.normal(0.0, hardware.ENCODER_STD_RAD, hand_q.shape) if hardware_sensors else hand_q

  def turn_gyro_sample():
    quat = d.qpos[c_qadr + 3 : c_qadr + 7]
    return sample_ble_gyro(quat) if hardware_sensors else quat.copy()


  def sample_ble_gyro(true_quat: np.ndarray) -> np.ndarray:
    nonlocal yaw_drift_rad
    if args.gyro_noise_deg <= 0.0:
      return true_quat.copy()
    if hardware_sensors:
      vector = sensor_rng.normal(0.0, np.deg2rad(args.gyro_noise_deg), size=3)
      angle = np.linalg.norm(vector)
      noise = np.array([np.cos(angle / 2), *(np.sin(angle / 2) * vector / max(angle, 1e-12))])
      half_drift = yaw_drift_rate * (d.time - skill_start_time) / 2
      drift = np.array([np.cos(half_drift), 0.0, 0.0, np.sin(half_drift)])
      return quat_mul(drift, quat_mul(noise, true_quat))
    q_norm = np.asarray(true_quat, dtype=np.float64)
    q_norm = q_norm / (np.linalg.norm(q_norm) + 1e-12)
    yaw_drift_rad = float(
        np.clip(
            yaw_drift_rad + sensor_rng.normal(0.0, np.deg2rad(0.15 * args.gyro_noise_deg / 3.0)),
            -np.deg2rad(3.0),
            np.deg2rad(3.0),
        )
    )
    sigma = np.deg2rad(args.gyro_noise_deg)
    ang = float(np.clip(sensor_rng.normal(0.0, sigma), -2.0 * sigma, 2.0 * sigma))
    axis = sensor_rng.normal(0.0, 1.0, size=3)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    q_noise = np.array([np.cos(0.5 * ang), *(np.sin(0.5 * ang) * axis)], dtype=np.float64)
    q_drift = np.array([np.cos(0.5 * yaw_drift_rad), 0.0, 0.0, np.sin(0.5 * yaw_drift_rad)], dtype=np.float64)
    out = quat_mul(q_drift, quat_mul(q_norm, q_noise))
    return out / (np.linalg.norm(out) + 1e-12)

  def capture(hud1: str, hud2: str, repetitions: int = 1):
    if not args.no_video:
      trace.append((d.qpos.copy(), m.geom_rgba[sticker_ids].copy(), hud1, hud2, repetitions))

  def is_dropped() -> bool:
    cpos = d.site_xpos[cube_sid]
    ppos = d.site_xpos[palm_sid]
    return bool(dropped or cpos[2] < -0.02 or np.linalg.norm(cpos - ppos) > 0.16
                or not np.all(np.isfinite(d.qpos)))

  def set_contact_mode(mode: str):
    if not args.demo_physics:
      return
    # Use the solid contact envelope for whole-cube primitives and the two
    # physical layer colliders for TurnU. Keep the same hand and cube state.
    m.geom_contype[:] = default_contype
    m.geom_conaffinity[:] = default_conaffinity
    disabled = [whole_cube] if mode == "turn" else split_cube
    if mode == "roll":
      disabled = [*disabled, *middle_fingers]
    m.geom_contype[disabled] = 0
    m.geom_conaffinity[disabled] = 0
    m.geom_friction[whole_cube, :2] = (0.15, 0.005) if mode == "yaw" else (0.30, 0.05)
    d.eq_active[hinge_lock] = mode != "turn"
    d.qfrc_applied[u_dadr] = 0.0
    mujoco.mj_forward(m, d)

  def step_physics(turning: bool = False) -> float:
    nonlocal max_cardinal_twist, turning_range, dropped
    if use_hardware_controls:
      target_buffer[1:] = target_buffer[:-1].copy()
      target_buffer[0] = requested_ctrl
      increment = hardware.SERVO_SPEED_RAD_S * 0.05
      d.ctrl[:] = np.clip(target_buffer[args.action_delay_steps],
                          d.ctrl - increment, d.ctrl + increment)

    def apply_detent():
      angle = float(d.qpos[u_qadr])
      d.qfrc_applied[u_dadr] = -args.k_detent * (
          0.75 * np.sin(4.0 * angle) + 0.25 * np.sin(8.0 * angle)
      )

    min_angle = max_angle = float(d.qpos[u_qadr])
    if args.demo_physics:
      if turning:
        apply_detent()
      mujoco.mj_step(m, d, nstep=10)
    else:
      expected_time = d.time + 10 * m.opt.timestep
      palm_pos = d.site_xpos[palm_sid].copy()
      for _ in range(10):
        apply_detent()
        mujoco.mj_step(m, d)
        cube_pos = d.qpos[c_qadr : c_qadr + 3]
        offset = cube_pos - palm_pos
        dropped |= bool(cube_pos[2] < -0.02 or offset @ offset > 0.16**2)
        angle = float(d.qpos[u_qadr])
        if turning:
          hall.sample(angle)
        min_angle = min(min_angle, angle)
        max_angle = max(max_angle, angle)
      if abs(d.time - expected_time) > 1e-9:
        raise RuntimeError("MuJoCo simulation clock jumped during a control step")
    mujoco.mj_forward(m, d)
    camera.update(d.site_xpos[cube_sid][:2])
    peak_twist = max(abs(min_angle), abs(max_angle))
    if turning:
      turning_range = (min_angle, max_angle)
    else:
      max_cardinal_twist = max(max_cardinal_twist, peak_twist)
    return peak_twist

  def reindex_cube_to_identity(rotation: np.ndarray):
    """Re-index the cube and its active slice at a settled cubic orientation."""
    q_cur = d.qpos[c_qadr + 3 : c_qadr + 7].copy()
    R_world = quat_to_mat(q_cur)
    R_resid = R_world @ rotation.T
    q_resid = mat_to_quat(R_resid)

    # Rotate the sticker coordinates and the body-local angular velocity together.
    cube.rotate_whole(rotation)
    sync_mujoco_stickers(m, gmap, cube)
    d.qpos[c_qadr + 3 : c_qadr + 7] = q_resid
    d.qvel[c_dadr + 3 : c_dadr + 6] = rotation @ d.qvel[c_dadr + 3 : c_dadr + 6]
    mujoco.mj_forward(m, d)

  yaw_rescue_move = None
  last_fail_kind = None
  recoveries_used = 0

  def run_reorient(mode: str, move_idx: int, move_str: str, next_skill: str = "turn",
                   *, lateral_center: bool = False) -> bool:
    nonlocal total_steps, dropped, last_skill, skill_start_time, yaw_rescue_move, last_fail_kind
    yaw_mode = mode in ("yaw", "yaw_neg")
    last_was_yaw = last_skill in ("yaw", "yaw_neg")
    relax_n = args.yaw_relax_steps if yaw_mode else args.roll_relax_steps
    relax_alpha = args.yaw_relax_alpha if yaw_mode else 1.0
    if yaw_mode and not args.demo_physics and last_was_yaw and args.inter_yaw_relax_alpha > 0.0:
      relax_alpha = args.inter_yaw_relax_alpha
    yaw_uncurl = (args.sprint7_uncurl and yaw_mode and last_was_yaw
                  and (camera.xy[0] < .080 or abs(camera.xy[1]) > .018))
    if yaw_uncurl:
      relax_n, relax_alpha = 3, 1.0
      print(f"  [Move {move_idx} {move_str}] Consecutive Yaw uncurl")
    yaw_relax_ok = (
        yaw_uncurl
        or
        not yaw_mode
        or args.yaw_relax_mode == "always"
        or (args.yaw_relax_mode == "non_yaw" and (not last_was_yaw or args.inter_yaw_relax_alpha > 0.0))
        or (args.yaw_relax_mode == "after_turn" and last_skill == "turn")
    )
    if relax_n > 0 and relax_alpha > 0.0 and yaw_relax_ok and m.nkey > 0 and (args.demo_physics or total_steps > 0):
      use_open_relax = (
          not args.demo_physics
          and flip_sdim == 54
          and (yaw_uncurl or mode == "roll" or (yaw_mode and d.site_xpos[cube_sid][0] < 0.084))
      )
      base_relax_ctrl = ROLL_OPEN_CTRL if use_open_relax else m.key_ctrl[0].copy()
      home_ctrl = np.clip(base_relax_ctrl, lowers, uppers)
      start_ctrl = np.clip(requested_ctrl.copy(), lowers, uppers)
      target_ctrl = (1.0 - relax_alpha) * start_ctrl + relax_alpha * home_ctrl
      for r_i in range(1, relax_n + 1):
        frac = r_i / float(relax_n)
        requested_ctrl[:] = (1.0 - frac) * start_ctrl + frac * target_ctrl
        peak_twist = step_physics(turning=False)
        total_steps += 1
        capture(
            f"Move {move_idx}/{len(move_plan)}: {move_str}  |  Mode: RELAX BEFORE {mode.upper()}",
            f"Relax step: {r_i}/{relax_n}  |  Sim time: {total_steps * 0.05:5.1f}s",
        )
        if is_dropped():
          dropped = True
          print(f"  [Move {move_idx} {move_str}] DROPPED during pre-{mode.upper()} relax!")
          return False
        if not args.demo_physics and peak_twist >= DETENT_BOUNDARY:
          print(f"  [Move {move_idx} {move_str}] Detent slipped during pre-{mode.upper()} relax")
          return False
    set_contact_mode(mode)
    skill_start_time = float(d.time)
    roll_scale = args.roll_action_scale
    if mode == "roll":
      rel_mm = (d.site_xpos[cube_sid] - d.site_xpos[palm_sid]) * 1000.0
      if roll_scale is None:
        # Use smaller increments once the cube is seated below the palm site.
        # For 54-dim zero-camera Roll, determine initial unseated home state via total_steps == 0.
        if flip_sdim == 54:
          roll_scale = 0.5 if args.demo_physics else (0.45 if total_steps == 0 else 0.375)
        else:
          roll_scale = 0.5 if args.demo_physics else (0.45 if rel_mm[2] > 0 else 0.375)
      print(
          f"  [Move {move_idx} {move_str}] ROLL start: "
          f"rel_mm={rel_mm.round(1).tolist()}, "
          f"u_ang={np.degrees(float(d.qpos[u_qadr])):+.1f} deg, scale={roll_scale:.3f}"
      )
    rotation = ORIENTATION_ACTIONS[mode]
    goal_quat = mat_to_quat(rotation)
    cur_quat = d.qpos[c_qadr + 3 : c_qadr + 7].copy()
    hand_q = d.qpos[hand_qids].copy()
    motor_targets = requested_ctrl.copy()
    qpos_err_hist = np.zeros(8 * flip_hlen)
    cpos_err_hist = np.zeros(3 * flip_hlen)
    cori_err_hist = np.zeros(6 * flip_hlen)
    roll_pos = slice(roll_pos_adr, roll_pos_adr + 3)
    roll_quat = slice(roll_quat_adr, roll_quat_adr + 4)
    goal_inv = quat_inv(goal_quat)
    qpos_err_hist[:8] = hand_q - motor_targets
    cpos_err_hist[:3] = d.site_xpos[palm_sid] - d.sensordata[roll_pos]
    cori_err_hist[:6] = quat_to_mat(
        quat_mul(d.sensordata[roll_quat], goal_inv)
    ).ravel()[3:]
    last_act = np.zeros(8, dtype=np.float32)
    previous_act = last_act
    qpos_hist = np.tile(encoder_sample(hand_q), 3)
    act_hist = np.zeros(24, dtype=np.float64)
    uses_ble_gyro = yaw_mode or (mode == "roll" and flip_sdim == 54)
    gyro_quat = sample_ble_gyro(cur_quat) if uses_ble_gyro else cur_quat

    tol_rad = np.deg2rad(args.flip_tol_deg)
    settled = 0
    closest = np.inf
    max_twist = 0.0
    for step in range(args.max_flip_steps):
      if mode == "roll" and flip_sdim != 54:
        state_obs = np.concatenate([hand_q, qpos_err_hist, cpos_err_hist, cori_err_hist, last_act])
      else:
        relative = quat_to_mat(quat_mul(gyro_quat, quat_inv(goal_quat))).ravel()[3:]
        state_obs = np.concatenate([qpos_hist, act_hist, relative])
      act_np = infer(mode, state_obs)

      if mode == "roll":
        motor_targets = np.clip(requested_ctrl + act_np * roll_scale, lowers, uppers)
      else:
        targets = np.clip(motor_targets + act_np * 0.45, lowers, uppers)
        motor_targets = 0.85 * targets + 0.15 * motor_targets
      requested_ctrl[:] = motor_targets
      peak_twist = step_physics()
      max_twist = max(max_twist, peak_twist)
      total_steps += 1

      hand_q = d.qpos[hand_qids].copy()
      cur_quat = d.qpos[c_qadr + 3 : c_qadr + 7].copy()
      cpos_err = d.site_xpos[palm_sid] - d.sensordata[roll_pos]
      xmat_diff = quat_to_mat(quat_mul(d.sensordata[roll_quat], goal_inv)).ravel()[3:]

      qpos_err_hist = np.roll(qpos_err_hist, 8)
      qpos_err_hist[:8] = hand_q - motor_targets
      cpos_err_hist = np.roll(cpos_err_hist, 3)
      cpos_err_hist[:3] = cpos_err
      cori_err_hist = np.roll(cori_err_hist, 6)
      cori_err_hist[:6] = xmat_diff
      # CubeRoll90Real builds the observation before storing this step's action.
      last_act, previous_act = previous_act, act_np
      qpos_hist = np.concatenate([encoder_sample(hand_q), qpos_hist[:-8]])
      act_hist = np.concatenate([act_np, act_hist[:-8]])
      if (step + 1) % gyro_period == 0:
        gyro_quat = sample_ble_gyro(cur_quat) if uses_ble_gyro else cur_quat

      error = quat_angle_err(cur_quat, goal_quat)
      closest = min(error, closest)
      hud1 = f"Move {move_idx}/{len(move_plan)}: {move_str}  |  {mode.upper()} {-90 if mode == 'yaw_neg' else 90:+d} deg"
      twist = abs(float(d.qpos[u_qadr]))
      hud2 = f"Orientation error {np.degrees(error):.1f} deg  |  Layer twist {np.degrees(twist):.1f} deg  |  Time {total_steps * 0.05:.1f}s"
      capture(hud1, hud2)

      if is_dropped():
        dropped = True
        last_fail_kind = "drop"
        print(f"  [Move {move_idx} {move_str}] DROPPED during {mode} at step {step}")
        return False
      if not args.demo_physics and peak_twist >= DETENT_BOUNDARY:
        last_fail_kind = "detent_slip"
        print(f"  [Move {move_idx} {move_str}] Layer left its detent during {mode}: {np.degrees(peak_twist):.1f} deg")
        return False

      if (args.sprint9_roll360_guards and not args.demo_physics and mode == "yaw"
          and yaw_rescue_move != move_idx and step >= 35 and camera.xy[0] < 0.068
          and quat_to_mat(cur_quat)[2, 2] >= 0.85 and twist < np.deg2rad(20)):
        yaw_rescue_move = move_idx
        print(f"  [Move {move_idx} {move_str}] Mid-Yaw rollx4 rescue at cam_x={camera.xy[0]*1000:.1f} mm")
        d.qpos[u_qadr] = 0.0
        d.qvel[u_dadr] = 0.0
        mujoco.mj_forward(m, d)
        if not run_four_rolls(move_idx, move_str, "yaw"):
          return False
        if camera.xy[0] < 0.085:
          print(f"  [Move {move_idx} {move_str}] Mid-Yaw rescue ended short of 85 mm")
          return False
        return run_reorient(mode, move_idx, move_str, next_skill, lateral_center=lateral_center)

      speed = np.linalg.norm(d.qvel[c_dadr + 3 : c_dadr + 6])
      # Give the roll time to settle near the detent center. A seated cube
      # that stays a few degrees off-center can still enter TurnU safely.
      layer_tolerance = (
          ROLL_LATE_SETTLE_ANGLE
          if mode == "roll" and step >= ROLL_LATE_SETTLE_STEPS
          else (YAW_LATE_SETTLE_ANGLE if yaw_mode and step >= YAW_LATE_SETTLE_STEPS else DETENT_SETTLE_ANGLE)
      )
      layer_aligned = args.demo_physics or (
          twist <= layer_tolerance and abs(d.qvel[u_dadr]) <= DETENT_SETTLE_SPEED
      )
      if yaw_mode and (primitive_check or hardware_sensors or lateral_center):
        yaw_min_x = YAW_ROLL_HANDOFF_MIN_X if next_skill == "roll" else ROLL_SETTLE_MIN_X
        seated = camera.xy[0] >= yaw_min_x
        if lateral_center:
          seated &= abs(camera.xy[1]) <= 0.015
      elif mode != "roll" or args.demo_physics:
        seated = True
      elif flip_sdim == 54:
        seated = (
            camera.xy[0] >= ROLL_SETTLE_MIN_X
            and ROLL_SETTLE_MIN_Y
            <= (camera.xy[1] - d.site_xpos[palm_sid][1])
            <= ROLL_SETTLE_MAX_Y_OFFSET
            and (step >= ROLL_SETTLE_Z_TIMEOUT_STEPS or d.site_xpos[cube_sid][2] <= ROLL_SETTLE_MAX_Z)
        )
      else:
        seated = (
            d.sensordata[roll_pos][0] >= ROLL_SETTLE_MIN_X
            and abs(camera.xy[1] - d.site_xpos[palm_sid][1]) <= 0.008
            and (step >= ROLL_SETTLE_Z_TIMEOUT_STEPS or d.sensordata[roll_pos][2] <= ROLL_SETTLE_MAX_Z)
        )
      if error <= tol_rad and speed <= 2.2 and layer_aligned and seated:
        settled += 1
      else:
        settled = 0
      if settled >= 2:
        reindex_cube_to_identity(rotation)
        last_skill = mode
        print(f"  [Move {move_idx} {move_str}] {mode.upper()} OK in {(step+1)*0.05:.2f}s "
              f"(err={np.degrees(error):.1f} deg, peak layer twist={np.degrees(max_twist):.1f} deg)")
        return True

    last_fail_kind = "timeout"
    print(f"  [Move {move_idx} {move_str}] {'YAW' if yaw_mode else 'ROLL'} TIMEOUT "
          f"(closest error={np.degrees(closest):.1f} deg, peak layer twist={np.degrees(max_twist):.1f} deg, "
          f"cube={d.site_xpos[cube_sid].round(4).tolist()} m, "
          f"hinge={np.degrees(float(d.qpos[u_qadr])):+.1f} deg)")
    return False

  def run_four_rolls(move_idx: int, move_str: str, next_skill: str) -> bool:
    for roll_i in range(4):
      if not run_reorient("roll", move_idx, move_str, next_skill="roll" if roll_i < 3 else next_skill):
        return False
    return True

  def run_turn_u(n_ccw: int, move_idx: int, move_str: str, wrist_roll: bool,
                 _allow_roll360: bool = True) -> bool:
    nonlocal total_steps, dropped, last_skill, skill_start_time, last_fail_kind
    clockwise = n_ccw == 3 and "turn_neg" in policies
    direction = -1 if clockwise else 1
    physical_turns = 1 if clockwise else n_ccw
    policy = "turn_neg" if clockwise else "turn"
    alignment_tol = np.deg2rad(args.flip_tol_deg)

    def recover_via_roll360(completed_turns: int, reason: str) -> bool:
      nonlocal total_steps, dropped
      center = completed_turns * QUARTER_TURN
      if abs(float(d.qpos[u_qadr]) - center) > 0.20:
        print(f"  [Move {move_idx} {move_str}] TurnU detent outside rollx4 recovery tolerance")
        return False
      for _ in range(TURN_HOLD_STEPS):
        if (abs(float(d.qpos[u_qadr]) - center) <= DETENT_SETTLE_ANGLE
            and abs(float(d.qvel[u_dadr])) <= DETENT_SETTLE_SPEED):
          break
        step_physics(turning=True)
        total_steps += 1
        if is_dropped():
          dropped = True
          print(f"  [Move {move_idx} {move_str}] DROPPED during rollx4 pre-settle!")
          return False
        if abs(float(d.qpos[u_qadr]) - center) >= DETENT_BOUNDARY:
          print(f"  [Move {move_idx} {move_str}] Detent slipped during rollx4 pre-settle")
          return False
      if abs(float(d.qpos[u_qadr]) - center) > 0.20:
        return False
      c_mat = quat_to_mat(d.qpos[c_qadr + 3 : c_qadr + 7])
      rot = nearest_cube_rot(c_mat)
      if tuple(rot[:, 2]) != FACE_NORMALS["U"] or float(c_mat[2, 2]) < 0.85:
        return False
      if completed_turns > 0:
        cube.turn_top_ccw90(completed_turns)
        d.qpos[u_qadr] -= center
      reindex_cube_to_identity(rot)
      print(f"  [Move {move_idx} {move_str}] TurnU rollx4 forward-walk recovery "
            f"({reason}, committed={completed_turns}/{physical_turns}, cam_x={camera.xy[0]*1000:.1f}mm)")
      for r_k in range(4):
        if not run_reorient("roll", move_idx, move_str, next_skill="roll" if r_k < 3 else "turn"):
          return False
      return run_turn_u(n_ccw - completed_turns, move_idx, move_str, False, _allow_roll360=False)

    cube_quat = d.qpos[c_qadr + 3 : c_qadr + 7]
    if quat_angle_err(cube_quat, np.array([1.0, 0.0, 0.0, 0.0])) > alignment_tol:
      last_fail_kind = "timeout"
      print(f"  [Move {move_idx} {move_str}] Whole-cube pose outside TurnU handoff tolerance")
      return False
    relax_steps = args.turn_relax_steps
    relax_alpha = args.turn_relax_alpha
    cpos_before = d.site_xpos[cube_sid].copy()
    did_relax = False
    if relax_steps > 0 and relax_alpha > 0.0 and m.nkey > 0 and (args.demo_physics or total_steps > 0):
      did_relax = True
      home_ctrl = np.clip(m.key_ctrl[0].copy(), lowers, uppers)
      cradle_ctrl = home_ctrl.copy()
      if not args.demo_physics:
        cradle_ctrl[6] = args.turn_thumb_ctrl[0]
        cradle_ctrl[7] = args.turn_thumb_ctrl[1]
        cradle_ctrl = np.clip(cradle_ctrl, lowers, uppers)
      start_ctrl = np.clip(requested_ctrl.copy(), lowers, uppers)
      target_ctrl = (1.0 - relax_alpha) * start_ctrl + relax_alpha * cradle_ctrl
      if not args.demo_physics and args.turn_thumb_alpha >= 0.0:
        ta = args.turn_thumb_alpha
        target_ctrl[6:] = (1.0 - ta) * start_ctrl[6:] + ta * cradle_ctrl[6:]
      for r_i in range(1, relax_steps + 1):
        frac = r_i / float(relax_steps)
        requested_ctrl[:] = (1.0 - frac) * start_ctrl + frac * target_ctrl
        peak_twist = step_physics(turning=False)
        total_steps += 1
        capture(
            f"Move {move_idx}/{len(move_plan)}: {move_str}  |  Mode: RELAX TO HOME",
            f"Relax step: {r_i}/{relax_steps}  |  Sim time: {total_steps * 0.05:5.1f}s",
        )
        if is_dropped():
          dropped = True
          print(f"  [Move {move_idx} {move_str}] DROPPED during pre-TurnU relax!")
          return False
        if not args.demo_physics and peak_twist >= DETENT_BOUNDARY:
          last_fail_kind = "detent_slip"
          print(f"  [Move {move_idx} {move_str}] Detent slipped during pre-TurnU relax")
          return False
    set_contact_mode("turn")
    cpos_relaxed = d.site_xpos[cube_sid].copy()
    if did_relax:
      print(
          f"  [Move {move_idx} {move_str}] Pre-TurnU relax (alpha={relax_alpha:.2f}): "
          f"{cpos_before.round(4).tolist()} -> {cpos_relaxed.round(4).tolist()} m "
          f"(dx={(cpos_relaxed[0] - cpos_before[0]) * 1000:+.1f} mm)"
      )

    # Brief pre-turn settle so a cube perched off-center after reorientation settles onto a firmer base.
    settle_targets = np.clip(0.5 * requested_ctrl.copy(), lowers, uppers)
    for _ in range(args.turn_settle_steps):
      requested_ctrl[:] = settle_targets
      peak_twist = step_physics(turning=False)
      total_steps += 1
      capture(
          f"Move {move_idx}/{len(move_plan)}: {move_str}  |  Mode: SETTLE BEFORE TURN U",
          f"Sim time: {total_steps * 0.05:5.1f}s",
      )
      if is_dropped():
        dropped = True
        print(f"  [Move {move_idx} {move_str}] DROPPED during pre-turn settle!")
        return False
      if not args.demo_physics and peak_twist >= DETENT_BOUNDARY:
        last_fail_kind = "detent_slip"
        print(f"  [Move {move_idx} {move_str}] Detent slipped during pre-turn settle")
        return False

    cpos_init = np.concatenate([camera.xy, d.site_xpos[cube_sid][2:3]])
    rel_mm = (cpos_init - d.site_xpos[palm_sid]) * 1000.0
    xy_mm = float(np.hypot(rel_mm[0], rel_mm[1]))
    print(
        f"  [Move {move_idx} {move_str}] TurnU start: "
        f"cube={cpos_init.round(4).tolist()} m, rel_mm={rel_mm.round(1).tolist()}, "
        f"u_ang={np.degrees(float(d.qpos[u_qadr])):+.1f} deg"
    )
    if args.turn_seat_xy_mm > 0.0 and (
        xy_mm > args.turn_seat_xy_mm or rel_mm[2] < args.turn_seat_min_dz_mm
    ):
      last_fail_kind = "timeout"
      print(f"  [Move {move_idx} {move_str}] Cube off-seat before TurnU "
            f"(xy={xy_mm:.1f} mm, dz={rel_mm[2]:+.1f} mm)")
      return False
    if quat_angle_err(d.qpos[c_qadr + 3 : c_qadr + 7],
                      np.array([1.0, 0.0, 0.0, 0.0])) > alignment_tol:
      last_fail_kind = "timeout"
      print(f"  [Move {move_idx} {move_str}] Cube tilted during TurnU preparation")
      return False

    skill_start_time = float(d.time)
    hand_q = d.qpos[hand_qids].copy()
    motor_targets = np.clip(requested_ctrl.copy(), lowers, uppers)
    qpos_hist = np.tile(encoder_sample(hand_q), 3)
    act_hist = np.zeros(24, dtype=np.float64)
    gyro_quat = turn_gyro_sample()

    step_num = 0
    for turn_i in range(physical_turns):
      if (args.turnu_roll360_recovery and _allow_roll360 and not args.demo_physics
          and not clockwise and turn_i > 0 and float(camera.xy[0]) < 0.073):
        return recover_via_roll360(turn_i, f"pre-turn {turn_i+1}/{physical_turns}")
      thumb_uncurl = args.sprint7_uncurl and turn_i > 0
      relax_count = 4 if thumb_uncurl else args.inter_turn_relax_steps
      if turn_i > 0 and relax_count > 0 and args.inter_turn_relax_alpha > 0.0 and m.nkey > 0:
        home_ctrl = np.clip(m.key_ctrl[0].copy(), lowers, uppers)
        start_ctrl = np.clip(requested_ctrl.copy(), lowers, uppers)
        if args.desat_threshold > 0.0:
          clamped = np.clip(start_ctrl, -args.desat_threshold, args.desat_threshold)
          target_ctrl = (1.0 - args.inter_turn_relax_alpha) * start_ctrl + args.inter_turn_relax_alpha * clamped
        else:
          target_ctrl = (1.0 - args.inter_turn_relax_alpha) * start_ctrl + args.inter_turn_relax_alpha * home_ctrl
        prev_ang = turn_i * QUARTER_TURN
        for r_i in range(1, relax_count + 1):
          frac = min(1.0, r_i / float(3 if thumb_uncurl else relax_count))
          requested_ctrl[:] = (1.0 - frac) * start_ctrl + frac * target_ctrl
          if thumb_uncurl:
            thumb_target = np.clip(ROLL_OPEN_CTRL[6:], lowers[6:], uppers[6:])
            requested_ctrl[6:] = start_ctrl[6:] + (r_i / relax_count) * (thumb_target - start_ctrl[6:])
          step_physics(turning=True)
          step_num += 1
          total_steps += 1
          hand_q = d.qpos[hand_qids].copy()
          qpos_hist = np.concatenate([encoder_sample(hand_q), qpos_hist[:-8]])
          act_hist = np.concatenate([np.zeros(8, dtype=np.float64), act_hist[:-8]])
          if step_num % (gyro_period if hardware_sensors else 2) == 0:
            gyro_quat = turn_gyro_sample()
          capture(
              f"Move {move_idx}/{len(move_plan)}: {move_str}  |  Mode: DESATURATE ({turn_i+1}/{physical_turns})",
              f"Desat step: {r_i}/{relax_count}  |  Sim time: {total_steps * 0.05:5.1f}s",
          )
          if is_dropped():
            dropped = True
            print(f"  [Move {move_idx} {move_str}] DROPPED during inter-turn desat ({turn_i+1}/{physical_turns})!")
            return False
          u_ang = float(d.qpos[u_qadr])
          if not args.demo_physics and abs(u_ang - prev_ang) >= DETENT_BOUNDARY:
            print(f"  [Move {move_idx} {move_str}] Detent slipped during inter-turn desat: {np.degrees(u_ang):.1f} deg")
            return False
        motor_targets = np.clip(requested_ctrl.copy(), lowers, uppers)
        if thumb_uncurl:
          act_hist = np.zeros(24, dtype=np.float64)
          print(f"  [Move {move_idx} {move_str}] TurnU thumb re-index before turn {turn_i + 1}")
        if args.inter_turn_reset_hist:
          qpos_hist = np.tile(encoder_sample(hand_q), 3)
          act_hist = np.zeros(24, dtype=np.float64)
          gyro_quat = turn_gyro_sample()

      target_ang = direction * (turn_i + 1) * QUARTER_TURN
      hall.arm(target_ang)
      pause_left = 0
      turn_step = 0
      settled = False

      for _ in range(args.max_turn_steps + 6):
        paused = pause_left > 0
        if paused:
          act_np = np.zeros_like(motor_targets)
        else:
          if turn_step >= args.max_turn_steps:
            break
          turn_time = float(np.clip(turn_step / 100.0, 0.0, 1.0))
          observation = np.concatenate([qpos_hist, act_hist, gyro_quat, [direction, turn_time]])
          act_np = infer(policy, observation)
          proposed = np.clip(motor_targets + act_np * 0.45, lowers, uppers)
          motor_targets = 0.85 * proposed + 0.15 * motor_targets
          requested_ctrl[:] = motor_targets
          turn_step += 1

        step_physics(turning=True)
        step_num += 1
        total_steps += 1
        hand_q = d.qpos[hand_qids].copy()
        qpos_hist = np.concatenate([encoder_sample(hand_q), qpos_hist[:-8]])
        act_hist = np.concatenate([act_np, act_hist[:-8]])
        if step_num % gyro_period == 0:
          gyro_quat = turn_gyro_sample()
        capture(f"Move {move_idx} {move_str} | TURN U ({turn_i+1}/{physical_turns})",
                f"BLE event: {hall.triggered} | Settle steps remaining: {pause_left}")
        if is_dropped():
          dropped = True
          print(f"  [Move {move_idx} {move_str}] DROPPED during TurnU ({turn_i+1}/{physical_turns})")
          return False
        if paused:
          pause_left -= 1
          if pause_left == 0:
            settled = True
            break
        elif hall.triggered:
          print(f"    BLE quarter-turn event {turn_i + 1}/{physical_turns} "
                f"(target {np.degrees(target_ang):.0f} deg)")
          pause_left = 6

      if not settled:
        if (args.turnu_roll360_recovery and _allow_roll360 and not args.demo_physics
            and not clockwise and float(camera.xy[0]) < 0.075
            and abs(float(d.qpos[u_qadr]) - turn_i * QUARTER_TURN) <= 0.20):
          return recover_via_roll360(turn_i, f"timeout turn {turn_i+1}/{physical_turns}")
        last_fail_kind = "timeout"
        position = d.site_xpos[cube_sid].round(4).tolist()
        print(f"  [Move {move_idx} {move_str}] TURN U TIMEOUT at turn "
              f"{turn_i + 1}/{physical_turns} (no BLE event, cube={position})")
        return False
      # Simulation auditor only. The policy never uses this continuous angle.
      if abs(d.qpos[u_qadr] - target_ang) >= 0.20:
        last_fail_kind = "detent_slip"
        error = np.degrees(d.qpos[u_qadr] - target_ang)
        print(f"  [Move {move_idx} {move_str}] Layer left intended detent after BLE settle: {error:+.1f} deg")
        return False

    cube_quat = d.qpos[c_qadr + 3 : c_qadr + 7]
    c_mat = quat_to_mat(cube_quat)
    rotation = nearest_cube_rot(c_mat)
    error = quat_angle_err(cube_quat, mat_to_quat(rotation))
    need_square_up = (
        args.turnu_roll360_recovery and not args.demo_physics
        and tuple(rotation[:, 2]) == FACE_NORMALS["U"]
        and float(c_mat[2, 2]) >= 0.85 and error > alignment_tol
    )
    if not need_square_up and (tuple(rotation[:, 2]) != FACE_NORMALS["U"] or error > alignment_tol):
      last_fail_kind = "timeout"
      print(f"  [Move {move_idx} {move_str}] Cube lost its settled top-face pose during TurnU")
      return False

    # Advance the stickers only after the hinge settles at the measured target.
    cube.turn_top_ccw90(n_ccw)
    if args.demo_physics:
      d.qpos[u_qadr] = 0.0
      d.qvel[u_dadr] = 0.0
      d.qfrc_applied[u_dadr] = 0.0
    else:
      # Re-label the symmetric layer at its new detent. Preserve the measured
      # angle residual, hinge velocity and magnetic load across the handoff.
      d.qpos[u_qadr] -= direction * physical_turns * QUARTER_TURN
    reindex_cube_to_identity(rotation)
    if need_square_up:
      print(f"  [Move {move_idx} {move_str}] Post-TurnU rollx4 square-up "
            f"(err={np.degrees(error):.1f} deg, cam_x={camera.xy[0]*1000:.1f}mm)")
      for r_k in range(4):
        if not run_reorient("roll", move_idx, move_str, next_skill="roll" if r_k < 3 else "turn"):
          return False
      last_skill = "roll"
    else:
      last_skill = "turn"
    print(f"  [Move {move_idx}/{len(move_plan)} {move_str}] TURN U x{physical_turns} OK in {step_num*0.05:.2f}s")
    return True

  routes_used = []
  retries_used = 0
  best_trace = []
  most_moves_completed = 0

  def solve_from(index: int) -> bool:
    nonlocal total_steps, dropped, retries_used, best_trace, most_moves_completed
    if index == len(move_plan):
      return cube.is_solved()

    move, face_color, turns = move_plan[index]
    routes = reorientation_routes(cube.find_face_normal(face_color), args.prefer_reorientation,
                                  allow_yaw_neg=args.yaw_neg_ckpt is not None)
    if args.route_retries:
      saved = mujoco.MjData(m)
      mujoco.mj_copyData(saved, m, d)
      saved_stickers = cube.stickers.copy()
      saved_key, saved_steps, saved_frames = key, total_steps, len(trace)
    for attempt, route in enumerate(routes):
      if attempt:
        if retries_used >= args.route_retries:
          break
        retries_used += 1
        mujoco.mj_copyData(d, m, saved)
        cube.stickers = saved_stickers.copy()
        sync_mujoco_stickers(m, gmap, cube)
        key, total_steps, dropped = saved_key, saved_steps, False
        del trace[saved_frames:]
        print(f"  [Move {index + 1} {move}] Testing alternate route {' '.join(route)}")
      elif route:
        print(f"  [Move {index + 1} {move}] Reorientation route: {' '.join(route)}")
      wrist_roll = route == ("roll",) and camera.xy[0] < ROLL_SETTLE_MIN_X
      route_ok = True
      for r_idx, action in enumerate(route):
        next_skill = "roll" if "roll" in route[r_idx + 1:] else "turn"
        if not run_reorient(action, index + 1, move, next_skill=next_skill):
          route_ok = False
          break
      if not route_ok:
        continue
      assert cube.find_face_normal(face_color) == FACE_NORMALS["U"], "Wrong layer at handoff"
      if not run_turn_u(turns, index + 1, move, wrist_roll):
        continue
      if index + 1 > most_moves_completed:
        most_moves_completed = index + 1
        best_trace = trace.copy()
      routes_used.append(route)
      if solve_from(index + 1):
        return True
      routes_used.pop()
    return False

  def build_replan(cur_cube: RubiksCube3D):
    if cur_cube.is_solved():
      return []
    raw = kociemba.solve(cur_cube.to_kociemba_string()).split()
    out = []
    for mv in raw:
      fc = cur_cube.stickers[(FACE_NORMALS[mv[0]], FACE_NORMALS[mv[0]])]
      turns = 3 if len(mv) == 1 else (2 if mv[1:] == "2" else 1)
      out.append((mv, fc, turns))
    return out

  def attempt_hw_closed_loop_recovery(move_idx: int, move_str: str) -> bool:
    nonlocal total_steps, dropped, last_skill, recoveries_used, last_fail_kind, skill_start_time
    if (not args.hw_closed_loop_recovery or args.demo_physics or dropped
        or recoveries_used >= 3 or last_fail_kind not in ("timeout", "detent_slip")):
      return False
    fail_kind = last_fail_kind
    x_entry = float(camera.xy[0])
    y_entry = float(camera.xy[1])
    if abs(y_entry) > 0.026 or x_entry > 0.105 or x_entry < 0.060:
      print(f"  [Move {move_idx} {move_str}] Closed-loop recovery skipped: "
            f"cube near palm edge (cam_x={x_entry*1000:.1f}mm, cam_y={y_entry*1000:.1f}mm)")
      return False

    def ramp_ctrl(target_ctrl: np.ndarray, n_steps: int, label: str) -> bool:
      nonlocal total_steps, dropped
      s_ctrl = np.clip(requested_ctrl.copy(), lowers, uppers)
      t_ctrl = np.clip(target_ctrl, lowers, uppers)
      for r_i in range(1, n_steps + 1):
        frac = r_i / float(n_steps)
        requested_ctrl[:] = (1.0 - frac) * s_ctrl + frac * t_ctrl
        step_physics(turning=False)
        total_steps += 1
        if is_dropped():
          dropped = True
          print(f"  [Move {move_idx} {move_str}] DROPPED during {label}!")
          return False
      return True

    n_relax = 10 if fail_kind == "detent_slip" else 6
    home_ctrl = np.clip(m.key_ctrl[0].copy(), lowers, uppers)
    set_contact_mode("yaw")
    if not ramp_ctrl(home_ctrl, n_relax, "closed-loop recovery relax"):
      return False
    for _ in range(10):
      u_now = float(d.qpos[u_qadr])
      nearest_ang = round(u_now / QUARTER_TURN) * QUARTER_TURN
      if abs(u_now - nearest_ang) <= 0.25 and abs(float(d.qvel[u_dadr])) <= 0.5:
        break
      requested_ctrl[:] = home_ctrl
      step_physics(turning=False)
      total_steps += 1
      if is_dropped():
        dropped = True
        print(f"  [Move {move_idx} {move_str}] DROPPED during closed-loop magnet settle!")
        return False

    u_now = float(d.qpos[u_qadr])
    nearest_ang = round(u_now / QUARTER_TURN) * QUARTER_TURN
    if abs(u_now - nearest_ang) > 0.25:
      x_cur, y_cur = float(camera.xy[0]), float(camera.xy[1])
      if 0.070 <= x_cur <= 0.102 and abs(y_cur) <= 0.023:
        open_ctrl = np.clip(0.55 * home_ctrl + 0.45 * ROLL_OPEN_CTRL, lowers, uppers)
        if not ramp_ctrl(open_ctrl, 4, "closed-loop magnet release"):
          return False
        for _ in range(8):
          u_now = float(d.qpos[u_qadr])
          nearest_ang = round(u_now / QUARTER_TURN) * QUARTER_TURN
          if abs(u_now - nearest_ang) <= 0.22 and abs(float(d.qvel[u_dadr])) <= 0.5:
            break
          requested_ctrl[:] = open_ctrl
          step_physics(turning=False)
          total_steps += 1
          if is_dropped():
            dropped = True
            print(f"  [Move {move_idx} {move_str}] DROPPED during closed-loop magnet release hold!")
            return False
        if not ramp_ctrl(home_ctrl, 4, "closed-loop magnet re-close"):
          return False

      u_now = float(d.qpos[u_qadr])
      nearest_ang = round(u_now / QUARTER_TURN) * QUARTER_TURN
      c_mat_now = quat_to_mat(d.qpos[c_qadr + 3 : c_qadr + 7])
      x_cur, y_cur = float(camera.xy[0]), float(camera.xy[1])
      if (abs(u_now - nearest_ang) > 0.25 and float(c_mat_now[2, 2]) >= 0.85
          and 0.072 <= x_cur <= 0.102 and abs(y_cur) <= 0.023):
        set_contact_mode("turn")
        skill_start_time = float(d.time)
        hand_q = d.qpos[hand_qids].copy()
        motor_targets = np.clip(requested_ctrl.copy(), lowers, uppers)
        qpos_hist = np.tile(encoder_sample(hand_q), 3)
        act_hist = np.zeros(24, dtype=np.float64)
        gyro_quat = turn_gyro_sample()
        for t_step in range(45):
          turn_time = float(np.clip(t_step / 100.0, 0.0, 1.0))
          obs_vec = np.concatenate([qpos_hist, act_hist, gyro_quat, [1.0, turn_time]])
          act_np = infer("turn", obs_vec)
          mt_new = np.clip(motor_targets + act_np * 0.45, lowers, uppers)
          motor_targets = 0.85 * mt_new + 0.15 * motor_targets
          requested_ctrl[:] = motor_targets
          step_physics(turning=True)
          total_steps += 1
          if is_dropped():
            dropped = True
            print(f"  [Move {move_idx} {move_str}] DROPPED during closed-loop TurnU saddle nudge!")
            return False
          hand_q = d.qpos[hand_qids].copy()
          qpos_hist = np.concatenate([encoder_sample(hand_q), qpos_hist[:-8]])
          act_hist = np.concatenate([act_np, act_hist[:-8]])
          if (t_step + 1) % gyro_period == 0:
            gyro_quat = turn_gyro_sample()
          u_now = float(d.qpos[u_qadr])
          nearest_ang = round(u_now / QUARTER_TURN) * QUARTER_TURN
          if abs(u_now - nearest_ang) <= 0.35:
            break
        set_contact_mode("yaw")
        if not ramp_ctrl(home_ctrl, 6, "closed-loop post-nudge relax"):
          return False
        for _ in range(12):
          u_now = float(d.qpos[u_qadr])
          nearest_ang = round(u_now / QUARTER_TURN) * QUARTER_TURN
          if abs(u_now - nearest_ang) <= 0.22 and abs(float(d.qvel[u_dadr])) <= 0.5:
            break
          requested_ctrl[:] = home_ctrl
          step_physics(turning=False)
          total_steps += 1
          if is_dropped():
            dropped = True
            print(f"  [Move {move_idx} {move_str}] DROPPED during closed-loop post-nudge settle!")
            return False

    u_now = float(d.qpos[u_qadr])
    snapped_turns = int(round(u_now / QUARTER_TURN))
    if abs(u_now - snapped_turns * QUARTER_TURN) > 0.36:
      print(f"  [Move {move_idx} {move_str}] Closed-loop recovery failed: layer unsettled ({np.degrees(u_now):.1f} deg)")
      return False
    if snapped_turns != 0:
      cube.turn_top_ccw90(snapped_turns % 4)
      d.qpos[u_qadr] -= snapped_turns * QUARTER_TURN

    cur_quat = d.qpos[c_qadr + 3 : c_qadr + 7].copy()
    q_meas = sample_ble_gyro(cur_quat)
    r_snap = nearest_cube_rot(quat_to_mat(q_meas))
    x_cur, y_cur = float(camera.xy[0]), float(camera.xy[1])
    if (quat_angle_err(cur_quat, mat_to_quat(r_snap)) > np.deg2rad(22)
        and 0.070 <= x_cur <= 0.102 and abs(y_cur) <= 0.020):
      settle_open = np.clip(0.60 * home_ctrl + 0.40 * ROLL_OPEN_CTRL, lowers, uppers)
      if not ramp_ctrl(settle_open, 5, "closed-loop palm settle open"):
        return False
      for _ in range(12):
        requested_ctrl[:] = settle_open
        step_physics(turning=False)
        total_steps += 1
        if is_dropped():
          dropped = True
          print(f"  [Move {move_idx} {move_str}] DROPPED during closed-loop palm settle hold!")
          return False
        cur_quat = d.qpos[c_qadr + 3 : c_qadr + 7].copy()
        c_mat_s = quat_to_mat(cur_quat)
        r_s = nearest_cube_rot(c_mat_s)
        angvel = float(np.linalg.norm(d.qvel[c_dadr + 3 : c_dadr + 6]))
        if angvel < 0.5 and (
            quat_angle_err(cur_quat, mat_to_quat(r_s)) <= np.deg2rad(22)
            or float(np.max(np.abs(c_mat_s[2, :]))) >= 0.92
        ):
          break
      if not ramp_ctrl(home_ctrl, 5, "closed-loop palm settle close"):
        return False
      u_after = float(d.qpos[u_qadr])
      extra_turns = int(round(u_after / QUARTER_TURN))
      if abs(u_after - extra_turns * QUARTER_TURN) > 0.36:
        print(f"  [Move {move_idx} {move_str}] Closed-loop recovery failed: layer unsettled after palm settle ({np.degrees(u_after):.1f} deg)")
        return False
      if extra_turns != 0:
        cube.turn_top_ccw90(extra_turns % 4)
        d.qpos[u_qadr] -= extra_turns * QUARTER_TURN
        snapped_turns += extra_turns
      cur_quat = d.qpos[c_qadr + 3 : c_qadr + 7].copy()
      q_meas = sample_ble_gyro(cur_quat)
      r_snap = nearest_cube_rot(quat_to_mat(q_meas))

    c_mat_final = quat_to_mat(cur_quat)
    face_flat = float(np.max(np.abs(c_mat_final[2, :]))) >= 0.90
    if not face_flat and quat_angle_err(cur_quat, mat_to_quat(r_snap)) > np.deg2rad(35):
      print(f"  [Move {move_idx} {move_str}] Closed-loop recovery failed: cube not settled on a face")
      return False
    reindex_cube_to_identity(r_snap)
    recoveries_used += 1
    last_skill = "init"

    x_now, y_now = float(camera.xy[0]), float(camera.xy[1])
    ori_err = quat_angle_err(d.qpos[c_qadr + 3 : c_qadr + 7], np.array([1.0, 0.0, 0.0, 0.0]))
    ok = True
    if x_now > 0.096 and y_now < -0.016:
      print(f"  [Move {move_idx} {move_str}] Closed-loop post-recovery skipped: "
            f"front-right palm edge (cam_x={x_now*1000:.1f}mm, cam_y={y_now*1000:.1f}mm)")
      return False
    if y_now < -0.014 and x_now >= 0.072:
      ok = run_reorient("yaw", move_idx, move_str, next_skill="turn", lateral_center=True)
    elif ori_err > np.deg2rad(28) and 0.074 <= x_now <= 0.099:
      ok = run_reorient("yaw", move_idx, move_str, next_skill="turn", lateral_center=(abs(y_now) > 0.014))
    elif x_now < 0.082 or y_now > 0.014 or ori_err > np.deg2rad(args.flip_tol_deg):
      if abs(y_now) <= 0.022:
        ok = run_four_rolls(move_idx, move_str, "turn")
      elif x_now >= 0.072:
        ok = run_reorient("yaw", move_idx, move_str, next_skill="turn", lateral_center=True)

    if not ok:
      if not dropped and recoveries_used < 3 and last_fail_kind in ("timeout", "detent_slip"):
        return attempt_hw_closed_loop_recovery(move_idx, move_str)
      return False

    last_fail_kind = None
    print(f"  [Closed-Loop Recovery {recoveries_used}/3] kind={fail_kind}, "
          f"Hall={snapped_turns:+d}x90 deg, cam_x={camera.xy[0]*1000:.1f}mm, "
          f"cam_y={camera.xy[1]*1000:.1f}mm -> replanning from true sticker state")
    return True

  def solve_closed_loop() -> bool:
    nonlocal most_moves_completed, best_trace, move_plan, last_fail_kind, yaw_rescue_move
    index = 0
    total_verified = 0
    while index < len(move_plan):
      move, face_color, turns = move_plan[index]
      route = next(reorientation_routes(
          cube.find_face_normal(face_color), args.prefer_reorientation,
          allow_yaw_neg=args.yaw_neg_ckpt is not None,
      ))
      if route:
        print(f"  [Move {index + 1} {move}] Reorientation route: {' '.join(route)}")
      wrist_roll = route == ("roll",) and camera.xy[0] < ROLL_SETTLE_MIN_X
      route_ok = True
      remaining = deque(route)
      executed = []
      yaw_roll360_used = False
      lateral_roll360_used = False
      yaw_rescue_move = None
      last_fail_kind = None
      while remaining:
        action = remaining.popleft()
        if (args.sprint9_roll360_guards and not args.demo_physics and action == "roll"
            and not lateral_roll360_used and abs(float(camera.xy[1])) > 0.022
            and quat_to_mat(d.qpos[c_qadr + 3 : c_qadr + 7])[2, 2] >= 0.85):
          lateral_roll360_used = True
          if float(camera.xy[1]) < -0.018 and float(camera.xy[0]) >= 0.072:
            if not run_reorient("yaw", index + 1, move, next_skill="roll", lateral_center=True):
              route_ok = False
              break
            executed.append("yaw")
            remaining = deque(next(reorientation_routes(
                cube.find_face_normal(face_color), args.prefer_reorientation,
                allow_yaw_neg=args.yaw_neg_ckpt is not None,
            )))
            continue
          if not run_four_rolls(index + 1, move, "roll"):
            route_ok = False
            break
        if (args.turnu_roll360_recovery and not args.demo_physics
            and action in ("yaw", "yaw_neg") and not yaw_roll360_used
            and float(camera.xy[0]) < 0.074):
          yaw_roll360_used = True
          for r_k in range(4):
            if not run_reorient("roll", index + 1, move, next_skill="roll" if r_k < 3 else "turn"):
              route_ok = False
              break
          if not route_ok:
            break
        next_skill = "roll" if "roll" in remaining else "turn"
        if not run_reorient(action, index + 1, move, next_skill=next_skill):
          route_ok = False
          break
        executed.append(action)
      move_ok = route_ok
      if move_ok:
        assert cube.find_face_normal(face_color) == FACE_NORMALS["U"], "Wrong layer at handoff"
        move_ok = run_turn_u(turns, index + 1, move, wrist_roll)
      if move_ok:
        total_verified += 1
        most_moves_completed = max(most_moves_completed, total_verified)
        best_trace = trace.copy()
        routes_used.append(tuple(executed))
        index += 1
      elif attempt_hw_closed_loop_recovery(index + 1, move):
        if cube.is_solved():
          return True
        move_plan = build_replan(cube)
        index = 0
        print(f"  [Closed-Loop Replan] {len(move_plan)} moves remaining: {' '.join(m[0] for m in move_plan)}")
      else:
        return False
    return cube.is_solved()

  set_contact_mode("yaw")
  if args.test_chain:
    for index, skill in enumerate(args.test_chain, 1):
      print(f"Primitive {index}/{len(args.test_chain)} {skill}: start x={d.site_xpos[cube_sid][0]:.4f} m")
      if skill in ORIENTATION_ACTIONS:
        next_skill = "turn"
        for rem_skill in args.test_chain[index:]:
          if rem_skill == "roll":
            next_skill = "roll"
            break
          if rem_skill not in ORIENTATION_ACTIONS:
            break
        passed = run_reorient(skill, index, skill, next_skill=next_skill)
      else:
        passed = run_turn_u(int(skill[1:] or "1"), index, skill, False)
      if not passed:
        print(f"Primitive chain FAIL at {skill}, drops={int(dropped)}")
        return False
    print(f"Primitive chain PASS in {total_steps * .05:.2f}s, drops={int(dropped)}")
    return True
  if args.test_turn_chain:
    passed = all(run_turn_u(count, index, f"U x{count}", False)
                 for index, count in enumerate(args.test_turn_chain, 1))
    print(f"TurnU chain {'PASS' if passed else 'FAIL'} "
          f"x={d.site_xpos[cube_sid][0]:.4f} m, drops={int(dropped)}")
    return passed
  if args.test_yaw or args.test_yaw_neg:
    mode = "yaw_neg" if args.test_yaw_neg else "yaw"
    print(f"Yaw start x={d.site_xpos[cube_sid][0]:.4f} m")
    passed = run_reorient(mode, 1, "yaw-recovery")
    end_x = float(d.site_xpos[cube_sid][0])
    print(f"Yaw recovery {'PASS' if passed and end_x >= ROLL_SETTLE_MIN_X else 'FAIL'} "
          f"x={end_x:.4f} m, drops={int(dropped)}")
    return passed and end_x >= ROLL_SETTLE_MIN_X
  capture(f"Scramble: {' '.join(scramble)}", f"Kociemba plan ({len(move_plan)} moves): {' '.join(raw_solution)}", 24)
  best_trace = trace.copy()
  solved = solve_closed_loop() if args.hw_closed_loop_recovery else solve_from(0)
  if args.hw_closed_loop_recovery:
    print(f"Closed-loop recoveries used: {recoveries_used}")
  if solved:
    capture("Cube solved", f"{len(move_plan)} face moves  |  Sim time {total_steps * 0.05:.1f}s  |  0 drops", 40)
    summary = f"=== FULL SOLVE SUCCEEDED! ({len(move_plan)} moves in {total_steps * 0.05:.1f}s sim time, 0 drops) ==="
    print(f"\n{summary}")
    if retries_used:
      print(f"Tested {retries_used} alternate routes during simulated planning.")
    print("Executed reorientation routes:")
    for (move, _, _), route in zip(move_plan, routes_used):
      print(f"  {move}: {' '.join(route) or 'face already up'}")
  else:
    summary = (f"=== SOLVE INCOMPLETE ({most_moves_completed}/{len(move_plan)} moves verified, "
               f"{total_steps * 0.05:.2f}s sim time, {int(dropped)} drops at stop, "
               f"{retries_used} alternate routes tried) ===")
    print(f"\n{summary}")
    if args.route_retries:
      trace = best_trace
    if trace:
      pos, colors, _, _, _ = trace[-1]
      trace.append((pos, colors, "Solve incomplete", f"{most_moves_completed}/{len(move_plan)} moves verified", 40))

  if inference_count:
    print(f"SIL inference {inference_count} calls, {inference_ns / inference_count / 1e6:.6f} ms mean")
  if case is not None:
    case.update(inference_count=inference_count, inference_ns=inference_ns, status="PASS" if solved else "FAIL", sim_time=total_steps * 0.05,
                peak_twist_deg=float(np.degrees(max_cardinal_twist)), summary=summary,
                drops=int(dropped), retries=retries_used)
  if not args.no_video:
    out = args.out if solved else args.out.with_stem(f"{args.out.stem}_incomplete")
    frame_count = write_rollout(m, sticker_ids, trace, out)
    print(f"Saved solve video ({frame_count} frames @ 20 fps) to: {out}")
  return solved


if __name__ == "__main__":
  raise SystemExit(0 if main() else 1)
