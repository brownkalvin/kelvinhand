"""Solve a simulated Rubik's Cube with Kociemba and learned hand primitives."""

import argparse
from collections import deque
from contextlib import redirect_stdout
import csv
from functools import lru_cache
from itertools import product
from pathlib import Path
import time
import traceback
import tempfile
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jp
import kociemba
import mediapy as media
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from brax.training.agents.ppo import networks as ppo_networks

from mujoco_playground._src.manipulation.amazing_hand import amazing_hand_constants as consts
from mujoco_playground._src.manipulation.amazing_hand import hardware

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
CKPT_ROOT = ROOT / "checkpoints"
if not CKPT_ROOT.is_dir():
  CKPT_ROOT = ROOT / "kelvinhand/checkpoints"
REFERENCE_LOGS = ROOT / "logs"
if not REFERENCE_LOGS.is_dir() and (ROOT.parent / "logs").is_dir():
  REFERENCE_LOGS = ROOT.parent / "logs"
ROLL_RUN = REFERENCE_LOGS / "AmazingHandCubeReorient-20261214-141830-reorient-roll90-warmstart.hA5lOZs7"
ROLL_REAL_CKPT = REFERENCE_LOGS / "AmazingHandCubeRoll90Real-20261215-095112-roll90Real_palmseat_25m/checkpoints/000013107200"
ROLL_ZEROCAM_CKPT = REFERENCE_LOGS / "AmazingHandCubeRoll90ZeroCam-20261215-160143-roll90ZeroCam_turnseat_dr_10m/checkpoints/000007864320"
if not ROLL_ZEROCAM_CKPT.is_dir():
  ROLL_ZEROCAM_CKPT = CKPT_ROOT / "roll90ZeroCam_turnseat_7m/000007864320"
YAW_RUN = REFERENCE_LOGS / "AmazingHandCubeFlipYaw-20261214-112124-flipYaw_s1_25m"
YAW_REAL_CKPT = REFERENCE_LOGS / "AmazingHandCubeFlipYawReal-20261214-184803-flipYawReal_dr_finetune_25m/checkpoints/000026214400"
TURNU_REAL_CKPT = REFERENCE_LOGS / "AmazingHandCubeTurnUReal-20261214-182726-turnUReal_dr_finetune_25m/checkpoints/000026214400"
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


@lru_cache(maxsize=None)
def plan_reorientation(face_normal: Tuple[int, int, int], prefer: str = "roll",
                       allow_yaw_neg: bool = False, limit_yaw: bool = False,
                       swap_3yaw: bool = False) -> Tuple[str, ...]:
  """Find a shortest sequence of enabled reorientations that raises the face."""
  order = sorted((name for name in ORIENTATION_ACTIONS if allow_yaw_neg or name != "yaw_neg"),
                 key=lambda name: name != prefer)
  queue = deque([(face_normal, ())])
  seen = {(face_normal, 0)}
  while queue:
    normal, actions = queue.popleft()
    if normal == FACE_NORMALS["U"]:
      if swap_3yaw and not allow_yaw_neg and not limit_yaw and actions == ("yaw", "yaw", "yaw", "roll"):
        return ("yaw", "roll", "roll", "roll")
      return actions
    for name in order:
      rotation = ORIENTATION_ACTIONS[name]
      new_normal = tuple(int(value) for value in rotation @ normal)
      yaw_count = (*actions, name).count("yaw") if limit_yaw else 0
      state = (new_normal, yaw_count)
      if yaw_count <= 1 and state not in seen:
        seen.add(state)
        queue.append((new_normal, (*actions, name)))
  raise ValueError(f"Cannot plan a reorientation for face normal {face_normal}")


def reorientation_routes(face_normal: Tuple[int, int, int], prefer: str = "roll",
                         allow_yaw_neg: bool = False, limit_yaw: bool = False,
                         swap_3yaw: bool = False):
  """Try the shortest route first, then alternate routes (prioritizing different first steps)."""
  actions = tuple(name for name in ORIENTATION_ACTIONS if allow_yaw_neg or name != "yaw_neg")
  shortest = plan_reorientation(face_normal, prefer, allow_yaw_neg, limit_yaw, swap_3yaw)
  yield shortest
  first_act = shortest[0] if shortest else None
  diff_first, same_first = [], []
  max_len = max(len(shortest) + 2, 5)
  for length in range(len(shortest), max_len + 1):
    for route in product(actions, repeat=length):
      if route == shortest or (limit_yaw and route.count("yaw") > 1):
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
  assert c.is_solved()


def clone_cube(cube: RubiksCube3D) -> RubiksCube3D:
  c = RubiksCube3D()
  c.stickers = cube.stickers.copy()
  return c


def kociemba_moves_to_plan(start_cube: RubiksCube3D, raw_moves: List[str]) -> List[Tuple[str, str, int]]:
  plan: List[Tuple[str, str, int]] = []
  for mv in raw_moves:
    face_color = start_cube.stickers[(FACE_NORMALS[mv[0]], FACE_NORMALS[mv[0]])]
    suffix = mv[1:] if len(mv) > 1 else ""
    n_ccw = 3 if suffix == "" else (2 if suffix == "2" else 1)
    plan.append((mv, face_color, n_ccw))
  return plan


def apply_color_turn(cube: RubiksCube3D, face_color: str, n_ccw: int) -> None:
  cur_norm = cube.find_face_normal(face_color)
  r_to_top = next(R for R in CUBE_ROTS if tuple(int(v) for v in (R @ cur_norm)) == FACE_NORMALS["U"])
  cube.rotate_whole(r_to_top)
  cube.turn_top_ccw90(n_ccw)
  cube.rotate_whole(r_to_top.T)


def simplify_plan(plan: List[Tuple[str, str, int]]) -> List[Tuple[str, str, int]]:
  out: List[Tuple[str, str, int]] = []
  for mv, face_color, n_ccw in plan:
    if out and out[-1][1] == face_color:
      merged = (out[-1][2] + n_ccw) % 4
      if merged == 0:
        out.pop()
      else:
        base = out[-1][0][0]
        suf = "" if merged == 3 else ("2" if merged == 2 else "'")
        out[-1] = (base + suf, face_color, merged)
    else:
      out.append((mv, face_color, n_ccw))
  return out


def score_move_plan(
    start_cube: RubiksCube3D,
    plan: List[Tuple[str, str, int]],
    prefer: str = "yaw",
    allow_yaw_neg: bool = False,
    limit_yaw: bool = False,
    swap_3yaw: bool = False,
    verify_solved: bool = True,
) -> Dict[str, Any]:
  n_roll = n_yaw = n_3yaw = n_turnu_3 = n_turnu_12 = 0
  if verify_solved:
    sim = clone_cube(start_cube)
    for _, face_color, n_ccw in plan:
      route = plan_reorientation(sim.find_face_normal(face_color), prefer,
                                 allow_yaw_neg, limit_yaw, swap_3yaw)
      n_roll += route.count("roll")
      n_yaw += route.count("yaw") + route.count("yaw_neg")
      n_3yaw += int(route == ("yaw", "yaw", "yaw", "roll"))
      n_turnu_3 += int(n_ccw == 3)
      n_turnu_12 += int(n_ccw in (1, 2))
      for a in route:
        sim.rotate_whole(ORIENTATION_ACTIONS[a])
      sim.turn_top_ccw90(n_ccw)
    assert sim.is_solved(), "Candidate move plan did not solve cube"
  else:
    # Fast 6-center tracking (exact route parity without rotating all 54 stickers).
    centers = {start_cube.stickers[(n, n)]: n for n in FACE_NORMALS.values()}
    for _, face_color, n_ccw in plan:
      route = plan_reorientation(centers[face_color], prefer,
                                 allow_yaw_neg, limit_yaw, swap_3yaw)
      n_roll += route.count("roll")
      n_yaw += route.count("yaw") + route.count("yaw_neg")
      n_3yaw += int(route == ("yaw", "yaw", "yaw", "roll"))
      n_turnu_3 += int(n_ccw == 3)
      n_turnu_12 += int(n_ccw in (1, 2))
      for a in route:
        rot = ORIENTATION_ACTIONS[a]
        centers = {col: (int(rot[0, 0]*v[0] + rot[0, 1]*v[1] + rot[0, 2]*v[2]),
                         int(rot[1, 0]*v[0] + rot[1, 1]*v[1] + rot[1, 2]*v[2]),
                         int(rot[2, 0]*v[0] + rot[2, 1]*v[1] + rot[2, 2]*v[2]))
                   for col, v in centers.items()}
  cost = 3.0 * n_roll + 2.5 * n_3yaw + 1.5 * n_turnu_3 + 0.8 * n_yaw + 0.5 * n_turnu_12
  return {
      "cost": cost,
      "n_roll": n_roll,
      "n_3yaw": n_3yaw,
      "n_turnu_3": n_turnu_3,
      "n_yaw": n_yaw,
      "n_turnu_12": n_turnu_12,
      "n_moves": len(plan),
  }


def plan_robot_cost_kociemba(
    cube: RubiksCube3D,
    prefer: str = "yaw",
    allow_yaw_neg: bool = False,
    limit_yaw: bool = False,
    swap_3yaw: bool = False,
) -> Tuple[List[Tuple[str, str, int]], Dict[str, Any]]:
  if cube.is_solved():
    return [], {"cost": 0.0, "n_roll": 0, "n_3yaw": 0, "n_turnu_3": 0,
                "n_yaw": 0, "n_turnu_12": 0, "n_moves": 0, "plan_ms": 0.0}
  t0 = time.perf_counter()
  candidates: List[List[Tuple[str, str, int]]] = []

  # 0-move prefix (default Kociemba)
  default_raw = kociemba.solve(cube.to_kociemba_string()).split()
  candidates.append(kociemba_moves_to_plan(cube, default_raw))

  # All 18 single-move prefixes
  single_moves: List[Tuple[str, str, int]] = []
  for f in ("U", "R", "F", "D", "L", "B"):
    col = cube.stickers[(FACE_NORMALS[f], FACE_NORMALS[f])]
    for suf, n_ccw in (("", 3), ("'", 1), ("2", 2)):
      single_moves.append((f + suf, col, n_ccw))

  for m1 in single_moves:
    c1 = clone_cube(cube)
    apply_color_turn(c1, m1[1], m1[2])
    tail = [] if c1.is_solved() else kociemba_moves_to_plan(c1, kociemba.solve(c1.to_kociemba_string()).split())
    candidates.append(simplify_plan([m1, *tail]))

  # Top-12 beam of 2-move prefixes ranked by partial robot cost
  two_move_scored: List[Tuple[float, Tuple[str, str, int], Tuple[str, str, int]]] = []
  for m1 in single_moves:
    for m2 in single_moves:
      if m2[1] == m1[1]:
        continue
      pcost = score_move_plan(cube, [m1, m2], prefer, allow_yaw_neg, limit_yaw,
                              swap_3yaw, verify_solved=False)["cost"]
      two_move_scored.append((pcost, m1, m2))
  two_move_scored.sort(key=lambda item: item[0])
  for _, m1, m2 in two_move_scored[:12]:
    c2 = clone_cube(cube)
    apply_color_turn(c2, m1[1], m1[2])
    apply_color_turn(c2, m2[1], m2[2])
    tail = [] if c2.is_solved() else kociemba_moves_to_plan(c2, kociemba.solve(c2.to_kociemba_string()).split())
    candidates.append(simplify_plan([m1, m2, *tail]))

  best_plan = candidates[0]
  best_stats = score_move_plan(cube, best_plan, prefer, allow_yaw_neg, limit_yaw, swap_3yaw, verify_solved=False)
  best_key = (best_stats["cost"], best_stats["n_roll"], best_stats["n_moves"])
  for cand in candidates[1:]:
    stats = score_move_plan(cube, cand, prefer, allow_yaw_neg, limit_yaw, swap_3yaw, verify_solved=False)
    key_val = (stats["cost"], stats["n_roll"], stats["n_moves"])
    if key_val < best_key:
      best_key = key_val
      best_plan = cand
      best_stats = stats

  best_stats = score_move_plan(cube, best_plan, prefer, allow_yaw_neg, limit_yaw, swap_3yaw, verify_solved=True)
  best_stats["plan_ms"] = (time.perf_counter() - t0) * 1000.0
  return best_plan, best_stats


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


def resolve_ckpt(folder: Path) -> Path:
  if (folder / "_METADATA").exists() or (folder / "manifest.ocdbt").exists():
    return folder
  subs = sorted(p for p in folder.glob("0*") if p.is_dir())
  if not subs:
    raise FileNotFoundError(f"No checkpoint subdirectory found in {folder}")
  return subs[-1]


@lru_cache(maxsize=16)
def load_brax_policy(ckpt_path: Path):
  params = ppo_ckpt.load(ckpt_path.as_posix())
  state_dim = int(params[0].mean["state"].shape[0])
  priv_dim = int(params[0].mean["privileged_state"].shape[0])
  ppo_net = ppo_networks.make_ppo_networks(
      observation_size={"state": state_dim, "privileged_state": priv_dim},
      action_size=8,
      preprocess_observations_fn=running_statistics.normalize,
      policy_hidden_layer_sizes=(512, 256, 128),
      value_hidden_layer_sizes=(512, 256, 128),
      policy_obs_key="state",
      value_obs_key="privileged_state",
  )
  fn = jax.jit(ppo_networks.make_inference_fn(ppo_net)((params[0], params[1]), deterministic=True))
  return fn, state_dim, priv_dim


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


def run_benchmark(argv, args):
  from audit_benchmark import generate_report

  out = args.output_dir
  out.mkdir(parents=True, exist_ok=True)
  summary = out / "summary.csv"
  rows = []
  # Refuse to replace old benchmark evidence, including after an interrupted run.
  with summary.open("x", newline="") as stream:
    fields = (
        "seed", "status", "sim_time", "peak_twist_deg", "summary", "last_error",
        "drops", "retries", "action_delay_steps", "physics_dr_seed",
    )
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    stream.flush()
    for seed in args.benchmark_seeds:
      row = dict(seed=seed, status="ERROR", sim_time="", peak_twist_deg="", summary="",
                 last_error="", drops="", retries="", action_delay_steps=args.action_delay_steps,
                 physics_dr_seed=(args.physics_dr_seed + seed if args.physics_dr_seed is not None
                                  else seed if args.randomize_physics else ""))
      with (out / f"seed_{seed}.log").open("x", buffering=1) as log, redirect_stdout(log):
        try:
          main(argv, case=row)
        except Exception as exc:
          row["last_error"] = str(exc)
          traceback.print_exc(file=log)
      if row["status"] == "FAIL":
        for line in reversed((out / f"seed_{seed}.log").read_text().splitlines()):
          if "[Move " in line:
            row["last_error"] = line.strip()
            break
      writer.writerow(row)
      stream.flush()
      rows.append(row)
      print(f"Seed {seed}: {row['status']} | {row['summary'] or row['last_error']}", flush=True)
  expected = 100 if args.randomize_physics or args.physics_dr_seed is not None else 50
  goal = 85 if expected == 100 else 40
  _, passed, total = generate_report(
      out, "Phase 4 hardware fidelity" if expected == 100 else "Phase 3b zero-camera",
      gate_goal=goal, gate_seeds=expected,
  )
  return (args.benchmark_seeds == tuple(range(1, expected + 1))
          and passed >= goal and total == expected
          and all(row["drops"] == 0 and row["retries"] == 0 for row in rows))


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
  parser.add_argument("--roll-handoff-dir", type=Path,
                      help="Save pre-policy Roll states following Yaw or TurnU for composed resets")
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
  parser.add_argument("--reorient_ckpt", "--roll_ckpt", type=Path, help="Override the roll checkpoint")
  parser.add_argument("--turnu-roll360-recovery", type=switch, default=False,
                      help="Use one +360 deg (roll x 4) forward-walk recovery inside TurnU when cube drifts rear")
  parser.add_argument("--sprint9-roll360-guards", type=switch, default=False,
                      help="Center before route Rolls and rescue rearward Yaw with four Rolls")
  parser.add_argument("--sprint9-turnu-unstall", type=switch, default=False,
                      help="Relax toward home once when a TurnU quarter-turn stalls near 45 degrees")
  parser.add_argument("--sprint10-roll-entry-guards", type=switch, default=False,
                      help="Pre-Roll rear-palm (<74mm), tightened lateral (>18mm), and mid-Roll lateral (>30mm) rollx4 guards")
  parser.add_argument("--sprint10-turnu-unstall", type=switch, default=False,
                      help="High-threshold (90-step) TurnU detent-peak unstall between 35 and 55 degrees")
  parser.add_argument("--robot-cost-kociemba", type=switch, default=False,
                      help="Search 0/1/2-move prefixes into Kociemba to minimize physical Roll and TurnU risk")
  parser.add_argument("--hw-closed-loop-recovery", type=switch, default=False,
                      help="Enable hardware-realistic in-hand closed-loop recovery (no state rewinding, max 3 per solve)")
  parser.add_argument("--swap-3yaw-route", type=switch, default=False,
                      help="Replace only the 4-move yaw yaw yaw roll route with yaw roll roll roll")
  parser.add_argument("--turnu-yaw-reseat", type=switch, default=False,
                      help="Use one active Yaw re-seat below 76 mm between quarter-turns")
  parser.add_argument("--limit-yaw-routes", type=switch, default=False,
                      help="Use at most one positive Yaw in planned routes and center before Roll")
  parser.add_argument("--yaw-neg-ckpt", type=Path, help="Enable the negative Yaw checkpoint")
  parser.add_argument("--test-yaw-neg", action="store_true", help="Test isolated negative Yaw recovery")
  parser.add_argument("--yaw_ckpt", type=Path, help="Override the yaw checkpoint for the selected physics")
  parser.add_argument("--turnu-neg-ckpt", type=Path, help="Replace three positive turns with one clockwise turn")
  parser.add_argument("--turnu_ckpt", type=Path, help="Override the TurnU checkpoint")
  parser.add_argument("--gyro-hz", type=float, default=10.0,
                      help="BLE smart-cube gyro update frequency in Hz (default 10 Hz)")
  parser.add_argument("--gyro-noise-deg", type=float, default=0.0,
                      help="Simulated BLE gyro 3D angular noise std in deg (plus slow yaw drift when > 0)")
  args = parser.parse_args(argv)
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
  if args.demo_physics and args.turnu_neg_ckpt:
    parser.error("Clockwise TurnU requires realistic physics")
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

  # Solve via Kociemba (optionally minimizing physical robot cost)
  limited_plan = args.limit_yaw_routes and not args.demo_physics
  swap_3yaw_plan = args.swap_3yaw_route and not args.demo_physics
  if args.robot_cost_kociemba:
    move_plan, plan_stats = plan_robot_cost_kociemba(
        cube, args.prefer_reorientation,
        allow_yaw_neg=args.yaw_neg_ckpt is not None,
        limit_yaw=limited_plan, swap_3yaw=swap_3yaw_plan,
    )
    raw_solution = [mv for mv, _, _ in move_plan]
  else:
    koci_str = cube.to_kociemba_string()
    raw_solution = [] if cube.is_solved() else kociemba.solve(koci_str).split()
    move_plan = kociemba_moves_to_plan(cube, raw_solution)
    plan_stats = score_move_plan(
        cube, move_plan, args.prefer_reorientation,
        allow_yaw_neg=args.yaw_neg_ckpt is not None,
        limit_yaw=limited_plan, swap_3yaw=swap_3yaw_plan, verify_solved=True,
    )

  print(f"Scramble ({len(scramble)}): {' '.join(scramble)}")
  if args.initial_orientation:
    print(f"Initial orientation: {args.initial_orientation} (whole cube rotated at setup)")
  print(f"Kociemba ({len(raw_solution)}): {' '.join(raw_solution)}")
  print(f"Plan cost: {plan_stats['cost']:.1f} (N_roll={plan_stats['n_roll']}, "
        f"N_3yaw={plan_stats['n_3yaw']}, N_turnu_3={plan_stats['n_turnu_3']}, "
        f"N_yaw={plan_stats['n_yaw']}"
        + (f", plan_ms={plan_stats['plan_ms']:.1f}" if "plan_ms" in plan_stats else "") + ")")

  # Load MuJoCo scene
  xml_path = consts.ROOT_PATH / "xmls/scene_mjx_rubiks_U.xml"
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
  hand_qids = np.array([m.jnt_qposadr[m.joint(n).id] for n in consts.JOINT_NAMES])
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

  roll_default = ROLL_RUN / "checkpoints/000005242880" if args.demo_physics else (
      ROLL_ZEROCAM_CKPT if ROLL_ZEROCAM_CKPT.is_dir() else ROLL_REAL_CKPT
  )
  flip_ckpt = resolve_ckpt((args.reorient_ckpt or roll_default).resolve())
  yaw_default = YAW_RUN / "checkpoints/000026214400" if args.demo_physics else YAW_REAL_CKPT
  yaw_ckpt = resolve_ckpt((args.yaw_ckpt or yaw_default).resolve())
  turn_default = CKPT_ROOT / "turnU_dr_292m" if args.demo_physics else TURNU_REAL_CKPT
  turn_ckpt = resolve_ckpt((args.turnu_ckpt or turn_default).resolve())
  print(f"Loading roll policy: {flip_ckpt}")
  flip_fn, flip_sdim, flip_pdim = load_brax_policy(flip_ckpt)
  if (args.benchmark_seeds or hardware_sensors) and flip_sdim != 54:
    raise ValueError("Hardware and benchmark evaluation requires a 54-input Roll policy")
  if flip_sdim == 54:
    flip_hlen = 3
    if not args.demo_physics:
      if not user_set_roll_relax_steps:
        args.roll_relax_steps = 5
      if not user_set_turn_relax_steps:
        args.turn_relax_steps = 4
      if not user_set_turn_relax_alpha:
        args.turn_relax_alpha = 0.80
      if not user_set_turn_thumb_ctrl:
        args.turn_thumb_ctrl = [0.50, -0.20]
  else:
    flip_hlen = (flip_sdim - 16) // 17
    assert 16 + 17 * flip_hlen == flip_sdim, f"Unexpected Flip obs dim {flip_sdim}"
  print(f"  Roll obs={flip_sdim}")
  print(f"Loading yaw policy: {yaw_ckpt}")
  yaw_fn, yaw_sdim, yaw_pdim = load_brax_policy(yaw_ckpt)
  assert yaw_sdim == 54, f"Unexpected yaw obs dim {yaw_sdim}"
  reorient_policies = {"roll": (flip_fn, flip_pdim), "yaw": (yaw_fn, yaw_pdim)}
  if args.yaw_neg_ckpt:
    yaw_neg_path = resolve_ckpt(args.yaw_neg_ckpt.resolve())
    print(f"Loading negative Yaw policy: {yaw_neg_path}")
    yaw_neg_fn, yaw_neg_sdim, yaw_neg_pdim = load_brax_policy(yaw_neg_path)
    assert yaw_neg_sdim == 54, f"Unexpected negative Yaw obs dim {yaw_neg_sdim}"
    reorient_policies["yaw_neg"] = (yaw_neg_fn, yaw_neg_pdim)
    print(f"  Negative Yaw obs={yaw_neg_sdim}")

  print(f"Loading TurnU policy: {turn_ckpt}")
  turn_fn, turn_sdim, turn_pdim = load_brax_policy(turn_ckpt)
  assert turn_sdim == 54, f"Unexpected TurnU obs dim {turn_sdim}"
  print(f"  TurnU obs={turn_sdim}")
  negative_turn = None
  if args.turnu_neg_ckpt:
    negative_path = resolve_ckpt(args.turnu_neg_ckpt.resolve())
    negative_fn, negative_size, negative_priv = load_brax_policy(negative_path)
    if negative_size != 54:
      raise ValueError(f"Clockwise TurnU actor has {negative_size} inputs, expected 54")
    negative_turn = (negative_fn, negative_priv)
    print(f"Loading clockwise TurnU policy (54 inputs): {negative_path}")

  # Warm up JIT
  key = jax.random.PRNGKey(args.seed)
  _ = flip_fn({"state": jp.zeros(flip_sdim), "privileged_state": jp.zeros(flip_pdim)}, key)
  _ = yaw_fn({"state": jp.zeros(yaw_sdim), "privileged_state": jp.zeros(yaw_pdim)}, key)
  _ = turn_fn({"state": jp.zeros(turn_sdim), "privileged_state": jp.zeros(turn_pdim)}, key)

  sticker_ids = np.array(list(gmap.values()))
  trace = []
  total_steps = 0
  dropped = False
  last_skill = "init"
  sensor_rng = np.random.default_rng(args.seed + 10007)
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
        min_angle = min(min_angle, angle)
        max_angle = max(max_angle, angle)
      if abs(d.time - expected_time) > 1e-9:
        raise RuntimeError("MuJoCo simulation clock jumped during a control step")
    mujoco.mj_forward(m, d)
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
  roll_lateral_rescue_move = None
  last_fail_kind = None
  recoveries_used = 0
  roll_handoffs = []

  def run_reorient(mode: str, move_idx: int, move_str: str, next_skill: str = "turn",
                   *, forward_seat: bool = False, lateral_center: bool = False) -> bool:
    nonlocal key, total_steps, dropped, last_skill, skill_start_time, yaw_rescue_move, roll_lateral_rescue_move, last_fail_kind
    yaw_mode = mode in ("yaw", "yaw_neg")
    last_was_yaw = last_skill in ("yaw", "yaw_neg")
    relax_n = args.yaw_relax_steps if yaw_mode else args.roll_relax_steps
    relax_alpha = args.yaw_relax_alpha if yaw_mode else 1.0
    if yaw_mode and not args.demo_physics and last_was_yaw and args.inter_yaw_relax_alpha > 0.0:
      relax_alpha = args.inter_yaw_relax_alpha
    yaw_relax_ok = (
        not yaw_mode
        or args.yaw_relax_mode == "always"
        or (args.yaw_relax_mode == "non_yaw" and (not last_was_yaw or args.inter_yaw_relax_alpha > 0.0))
        or (args.yaw_relax_mode == "after_turn" and last_skill == "turn")
    )
    if relax_n > 0 and relax_alpha > 0.0 and yaw_relax_ok and m.nkey > 0 and (args.demo_physics or total_steps > 0):
      use_open_relax = (
          not args.demo_physics
          and flip_sdim == 54
          and (mode == "roll" or (yaw_mode and d.site_xpos[cube_sid][0] < 0.084))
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
          last_fail_kind = "drop"
          print(f"  [Move {move_idx} {move_str}] DROPPED during pre-{mode.upper()} relax!")
          return False
        if not args.demo_physics and peak_twist >= DETENT_BOUNDARY:
          last_fail_kind = "detent_slip"
          print(f"  [Move {move_idx} {move_str}] Detent slipped during pre-{mode.upper()} relax")
          return False
    set_contact_mode(mode)
    skill_start_time = float(d.time)
    roll_scale = args.roll_action_scale
    if mode == "roll":
      if args.roll_handoff_dir is not None and last_skill in ("yaw", "yaw_neg", "turn"):
        roll_handoffs.append((d.qpos.copy(), d.qvel.copy(), requested_ctrl.copy(), last_skill))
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
    policy_fn, priv_dim = reorient_policies[mode]
    for step in range(args.max_flip_steps):
      if mode == "roll" and flip_sdim != 54:
        state_obs = np.concatenate([hand_q, qpos_err_hist, cpos_err_hist, cori_err_hist, last_act])
      else:
        relative = quat_to_mat(quat_mul(gyro_quat, quat_inv(goal_quat))).ravel()[3:]
        state_obs = np.concatenate([qpos_hist, act_hist, relative])
      key, ak = jax.random.split(key)
      act, _ = policy_fn({"state": jp.asarray(state_obs, dtype=jp.float32), "privileged_state": jp.zeros(priv_dim)}, ak)
      act_np = np.asarray(act, dtype=np.float64)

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
          and yaw_rescue_move != move_idx and step >= 35 and d.qpos[c_qadr] < 0.068
          and quat_to_mat(cur_quat)[2, 2] >= 0.85 and twist < np.deg2rad(20)):
        yaw_rescue_move = move_idx
        print(f"  [Move {move_idx} {move_str}] Mid-Yaw rollx4 rescue at x={d.qpos[c_qadr]*1000:.1f} mm")
        d.qpos[u_qadr] = 0.0
        d.qvel[u_dadr] = 0.0
        mujoco.mj_forward(m, d)
        if not run_four_rolls(move_idx, move_str, "yaw"):
          return False
        if d.qpos[c_qadr] < 0.085:
          print(f"  [Move {move_idx} {move_str}] Mid-Yaw rescue ended short of 85 mm")
          return False
        return run_reorient(mode, move_idx, move_str, next_skill,
                            forward_seat=forward_seat, lateral_center=lateral_center)

      if (args.sprint10_roll_entry_guards and not args.demo_physics and mode == "roll"
          and roll_lateral_rescue_move != move_idx and step >= 30
          and abs(float(d.qpos[c_qadr + 1])) > 0.030
          and twist < np.deg2rad(20)):
        c_mat = quat_to_mat(cur_quat)
        rot_cur = nearest_cube_rot(c_mat)
        if tuple(rot_cur[:, 2]) == FACE_NORMALS["U"] and float(c_mat[2, 2]) >= 0.85:
          roll_lateral_rescue_move = move_idx
          print(f"  [Move {move_idx} {move_str}] Mid-Roll rollx4 lateral rescue at y={d.qpos[c_qadr+1]*1000:.1f} mm")
          reindex_cube_to_identity(rot_cur)
          if not run_four_rolls(move_idx, move_str, "roll"):
            return False
          return run_reorient(mode, move_idx, move_str, next_skill,
                              forward_seat=forward_seat, lateral_center=lateral_center)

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
      if yaw_mode and (primitive_check or hardware_sensors or forward_seat or lateral_center):
        yaw_min_x = YAW_ROLL_HANDOFF_MIN_X if next_skill == "roll" else ROLL_SETTLE_MIN_X
        seated = d.site_xpos[cube_sid][0] >= yaw_min_x
        if lateral_center:
          seated &= abs(d.qpos[c_qadr + 1]) <= 0.015
      elif mode != "roll" or args.demo_physics:
        seated = True
      elif flip_sdim == 54:
        seated = (
            d.site_xpos[cube_sid][0] >= ROLL_SETTLE_MIN_X
            and ROLL_SETTLE_MIN_Y
            <= (d.site_xpos[cube_sid][1] - d.site_xpos[palm_sid][1])
            <= ROLL_SETTLE_MAX_Y_OFFSET
            and (step >= ROLL_SETTLE_Z_TIMEOUT_STEPS or d.site_xpos[cube_sid][2] <= ROLL_SETTLE_MAX_Z)
        )
      else:
        seated = (
            d.sensordata[roll_pos][0] >= ROLL_SETTLE_MIN_X
            and abs(d.site_xpos[cube_sid][1] - d.site_xpos[palm_sid][1]) <= 0.008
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
    nonlocal key, total_steps, dropped, last_skill, skill_start_time, last_fail_kind
    clockwise = n_ccw == 3 and negative_turn is not None
    direction = -1 if clockwise else 1
    physical_turns = 1 if clockwise else n_ccw
    policy, privileged_dim = negative_turn if clockwise else (turn_fn, turn_pdim)
    alignment_tol = np.deg2rad(args.flip_tol_deg)

    def recover_via_roll360(completed_turns: int, reason: str) -> bool:
      nonlocal total_steps, dropped
      center = completed_turns * QUARTER_TURN
      if abs(float(d.qpos[u_qadr]) - center) > 0.20:
        print(f"  [Move {move_idx} {move_str}] TurnU detent outside rollx4 recovery tolerance")
        return False
      # Let the passive magnetic detent settle before re-labeling and rolling.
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
        print(f"  [Move {move_idx} {move_str}] TurnU detent outside rollx4 recovery tolerance after settle")
        return False
      c_mat = quat_to_mat(d.qpos[c_qadr + 3 : c_qadr + 7])
      rot = nearest_cube_rot(c_mat)
      if tuple(rot[:, 2]) != FACE_NORMALS["U"] or float(c_mat[2, 2]) < 0.85:
        print(f"  [Move {move_idx} {move_str}] Cube not upright for rollx4 recovery (R22={c_mat[2, 2]:.3f})")
        return False
      if completed_turns > 0:
        cube.turn_top_ccw90(completed_turns)
        d.qpos[u_qadr] -= center
      reindex_cube_to_identity(rot)
      print(f"  [Move {move_idx} {move_str}] TurnU rollx4 forward-walk recovery "
            f"({reason}, committed={completed_turns}/{physical_turns}, "
            f"x={d.site_xpos[cube_sid][0]*1000:.1f}mm)")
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

    cpos_init = d.site_xpos[cube_sid]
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
    committed_turns = 0
    reseated = False
    for turn_i in range(physical_turns):
      cube_x = float(d.qpos[c_qadr])
      if (args.turnu_roll360_recovery and _allow_roll360 and not args.demo_physics
          and not clockwise and turn_i > 0 and cube_x < 0.073):
        return recover_via_roll360(turn_i, f"pre-turn {turn_i+1}/{physical_turns}")
      if args.turnu_yaw_reseat and not args.demo_physics and turn_i > 0 and not reseated and cube_x < 0.080:
        reseated = True
        center = turn_i * QUARTER_TURN
        if abs(d.qpos[u_qadr] - center) > 0.20:
          print(f"  [Move {move_idx} {move_str}] TurnU detent outside Yaw re-seat tolerance")
          return False
        print(f"  [Move {move_idx} {move_str}] TurnU mid-chain x={cube_x*1000:.1f}mm < 80mm "
              "-> running Yaw forward-walk re-seat")
        # Commit the settled turns before rotating the cube's sticker frame.
        cube.turn_top_ccw90(turn_i)
        committed_turns = turn_i
        d.qpos[u_qadr] -= center
        sync_mujoco_stickers(m, gmap, cube)
        mujoco.mj_forward(m, d)
        if not run_reorient("yaw", move_idx, move_str, forward_seat=True):
          return False
        d.qpos[u_qadr] += center
        if abs(d.qpos[u_qadr] - center) > 0.20:
          print(f"  [Move {move_idx} {move_str}] TurnU detent slipped during Yaw re-seat")
          return False
        mujoco.mj_forward(m, d)
        skill_start_time = float(d.time)
        hand_q = d.qpos[hand_qids].copy()
        motor_targets = requested_ctrl.copy()
        qpos_hist = np.tile(encoder_sample(hand_q), 3)
        act_hist = np.zeros(24, dtype=np.float64)
        gyro_quat = turn_gyro_sample()
        step_num = 0

      if turn_i > 0 and args.inter_turn_relax_steps > 0 and args.inter_turn_relax_alpha > 0.0 and m.nkey > 0:
        home_ctrl = np.clip(m.key_ctrl[0].copy(), lowers, uppers)
        start_ctrl = np.clip(requested_ctrl.copy(), lowers, uppers)
        if args.desat_threshold > 0.0:
          clamped = np.clip(start_ctrl, -args.desat_threshold, args.desat_threshold)
          target_ctrl = (1.0 - args.inter_turn_relax_alpha) * start_ctrl + args.inter_turn_relax_alpha * clamped
        else:
          target_ctrl = (1.0 - args.inter_turn_relax_alpha) * start_ctrl + args.inter_turn_relax_alpha * home_ctrl
        prev_ang = turn_i * QUARTER_TURN
        for r_i in range(1, args.inter_turn_relax_steps + 1):
          frac = r_i / float(args.inter_turn_relax_steps)
          requested_ctrl[:] = (1.0 - frac) * start_ctrl + frac * target_ctrl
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
              f"Desat step: {r_i}/{args.inter_turn_relax_steps}  |  Sim time: {total_steps * 0.05:5.1f}s",
          )
          if is_dropped():
            dropped = True
            print(f"  [Move {move_idx} {move_str}] DROPPED during inter-turn desat ({turn_i+1}/{physical_turns})!")
            return False
          u_ang = float(d.qpos[u_qadr])
          if not args.demo_physics and abs(u_ang - prev_ang) >= DETENT_BOUNDARY:
            last_fail_kind = "detent_slip"
            print(f"  [Move {move_idx} {move_str}] Detent slipped during inter-turn desat: {np.degrees(u_ang):.1f} deg")
            return False
        motor_targets = np.clip(requested_ctrl.copy(), lowers, uppers)
        if args.inter_turn_reset_hist:
          qpos_hist = np.tile(encoder_sample(hand_q), 3)
          act_hist = np.zeros(24, dtype=np.float64)
          gyro_quat = turn_gyro_sample()

      directed_target = (turn_i + 1) * QUARTER_TURN
      target_ang = direction * directed_target
      upper_detent_limit = (
          directed_target + np.deg2rad(15) if clockwise else
          (turn_i * QUARTER_TURN + hardware.TURN_OVERSHOOT_LIMIT_RAD
           if hardware_sensors else directed_target + 0.5 * QUARTER_TURN)
      )
      settle_steps = 0
      detent_steps = 0
      hold_steps = 0
      hold_cooldown = 0
      holding_at_detent = False
      turn_step = 0
      done_this_turn = False
      final_realistic_turn = not clockwise and not args.demo_physics and turn_i == physical_turns - 1
      stall_steps = 0
      relax_steps_left = 0
      unstall_used = False
      start_ang = float(d.qpos[u_qadr])

      for _ in range(args.max_turn_steps):
        if relax_steps_left:
          act_np = np.zeros_like(motor_targets)
          relax_steps_left -= 1
          frac = (4 - relax_steps_left) / 4.0
          motor_targets = (1.0 - frac) * unstall_start_ctrl + frac * unstall_home_ctrl
          requested_ctrl[:] = motor_targets
        elif hold_steps:
          # Hold the previous finger targets while the passive detent settles.
          act_np = np.zeros_like(motor_targets)
          hold_steps -= 1
          if hold_steps == 0:
            holding_at_detent = False
            settle_steps = 0
            hold_cooldown = args.turn_hold_cooldown
        else:
          if hold_cooldown > 0:
            hold_cooldown -= 1
          turn_time = float(np.clip(turn_step / 100.0, 0.0, 1.0))
          state_obs = np.concatenate([qpos_hist, act_hist, gyro_quat, [direction, turn_time]]).astype(np.float32)
          key, ak = jax.random.split(key)
          act, _ = policy({"state": jp.asarray(state_obs), "privileged_state": jp.zeros(privileged_dim)}, ak)
          act_np = np.asarray(act, dtype=np.float64)
          mt_new = np.clip(motor_targets + act_np * 0.45, lowers, uppers)
          motor_targets = 0.85 * mt_new + 0.15 * motor_targets
          requested_ctrl[:] = motor_targets

        step_physics(turning=True)
        step_num += 1
        turn_step += 1
        total_steps += 1

        hand_q = d.qpos[hand_qids].copy()
        qpos_hist = np.concatenate([encoder_sample(hand_q), qpos_hist[:-8]])
        act_hist = np.concatenate([act_np, act_hist[:-8]])
        if step_num % (gyro_period if hardware_sensors else 2) == 0:
          gyro_quat = turn_gyro_sample()

        u_ang = float(d.qpos[u_qadr])
        u_vel = float(d.qvel[u_dadr])
        in_win = abs(u_ang - target_ang) <= 0.18
        is_slow = abs(u_vel) <= 1.2
        seat_ok = args.turn_final_min_x is None or d.site_xpos[cube_sid][0] >= args.turn_final_min_x
        if clockwise:
          seat_ok &= d.site_xpos[cube_sid][0] >= ROLL_SETTLE_MIN_X
        settle_steps = settle_steps + 1 if in_win and is_slow and seat_ok else 0
        if final_realistic_turn:
          layer_at_rest = (
              abs(u_ang - target_ang) <= DETENT_SETTLE_ANGLE
              and abs(u_vel) <= DETENT_SETTLE_SPEED and seat_ok
          )
          detent_steps = detent_steps + 1 if layer_at_rest else 0
          if settle_steps >= 6 and not holding_at_detent and hold_cooldown == 0 and hold_steps == 0:
            holding_at_detent = True
            hold_steps = TURN_HOLD_STEPS

        hud1 = f"Move {move_idx}/{len(move_plan)}: {move_str}  |  Mode: TURN U ({turn_i+1}/{physical_turns} x {direction * 90:+d} deg)"
        hud2 = f"U angle: {np.degrees(u_ang):5.1f} / {np.degrees(target_ang):.0f} deg  |  Sim time: {total_steps * 0.05:5.1f}s"
        capture(hud1, hud2)

        if is_dropped():
          dropped = True
          print(f"  [Move {move_idx} {move_str}] DROPPED during TurnU ({turn_i+1}/{physical_turns})!")
          return False
        directed_min, directed_max = turning_range if not clockwise else (
            -turning_range[1], -turning_range[0])
        if not args.demo_physics and not (
            directed_target - 1.5 * QUARTER_TURN <= directed_min
            and directed_max < upper_detent_limit
        ):
          crossing = direction * (directed_max if directed_max >= upper_detent_limit
                                  else directed_min)
          print(f"  [Move {move_idx} {move_str}] Layer passed the intended detent: "
                f"{np.degrees(crossing):.1f} deg for target {np.degrees(target_ang):.0f} deg")
          return False

        if (detent_steps if final_realistic_turn else settle_steps) >= 6:
          print(f"    Turn {turn_i + 1}/{physical_turns} settled at {np.degrees(u_ang):.1f} deg "
                f"(target {np.degrees(target_ang):.0f} deg, "
                f"cube={d.site_xpos[cube_sid].round(4).tolist()}, "
                f"hand_q={hand_q.round(3).tolist()})")
          done_this_turn = True
          break

        if args.sprint9_turnu_unstall and not args.demo_physics and not unstall_used and m.nkey:
          stalled = 30.0 <= abs(np.degrees(u_ang - start_ang)) <= 60.0 and abs(u_vel) < 0.15
          stall_steps = stall_steps + 1 if stalled else 0
          if stall_steps == 45:
            unstall_used = True
            relax_steps_left = 4
            unstall_start_ctrl = motor_targets.copy()
            unstall_home_ctrl = np.clip(m.key_ctrl[0], lowers, uppers)
            act_hist.fill(0.0)
            print(f"  [Move {move_idx} {move_str}] TurnU detent unstall at {np.degrees(u_ang):.1f} deg")
        elif args.sprint10_turnu_unstall and not args.demo_physics and not unstall_used and m.nkey:
          stalled = 35.0 <= abs(np.degrees(u_ang - start_ang)) <= 55.0 and abs(u_vel) < 0.10
          stall_steps = stall_steps + 1 if stalled else 0
          if stall_steps == 90:
            unstall_used = True
            relax_steps_left = 4
            unstall_start_ctrl = motor_targets.copy()
            unstall_home_ctrl = np.clip(m.key_ctrl[0], lowers, uppers)
            act_hist.fill(0.0)
            print(f"  [Move {move_idx} {move_str}] TurnU detent unstall (90-step) at {np.degrees(u_ang):.1f} deg")

      if not done_this_turn:
        if (args.turnu_roll360_recovery and _allow_roll360 and not args.demo_physics
            and not clockwise and float(d.qpos[c_qadr]) < 0.075
            and abs(float(d.qpos[u_qadr]) - turn_i * QUARTER_TURN) <= 0.20):
          return recover_via_roll360(turn_i, f"timeout turn {turn_i+1}/{physical_turns}")
        last_fail_kind = "timeout"
        cpos_now = d.site_xpos[cube_sid]
        ppos_now = d.site_xpos[palm_sid]
        print(
            f"  [Move {move_idx} {move_str}] TURN U TIMEOUT at turn {turn_i+1}/{physical_turns} "
            f"(ang={np.degrees(d.qpos[u_qadr]):.1f} deg, "
            f"cube={np.round(cpos_now, 4).tolist()}, palm={np.round(ppos_now, 4).tolist()})"
        )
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
    cube.turn_top_ccw90(n_ccw - committed_turns)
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
            f"(err={np.degrees(error):.1f} deg, x={d.site_xpos[cube_sid][0]*1000:.1f}mm)")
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
    nonlocal key, total_steps, dropped, retries_used, best_trace, most_moves_completed, yaw_rescue_move, roll_lateral_rescue_move
    if index == len(move_plan):
      return cube.is_solved()

    move, face_color, turns = move_plan[index]
    limited = args.limit_yaw_routes and not args.demo_physics
    routes = reorientation_routes(cube.find_face_normal(face_color), args.prefer_reorientation,
                                  allow_yaw_neg=args.yaw_neg_ckpt is not None, limit_yaw=limited,
                                  swap_3yaw=(args.swap_3yaw_route and not args.demo_physics))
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
      wrist_roll = route == ("roll",) and d.site_xpos[cube_sid][0] < ROLL_SETTLE_MIN_X
      route_ok = True
      remaining = deque(route)
      executed = []
      centered = False
      yaw_roll360_used = False
      lateral_roll360_used = False
      roll_entry_rear_used = False
      yaw_rescue_move = None
      roll_lateral_rescue_move = None
      while remaining:
        action = remaining.popleft()
        if limited and action == "roll" and not centered and abs(d.qpos[c_qadr + 1]) > 0.024:
          centered = True
          print(f"  [Move {index + 1} {move}] Lateral Roll guard: y={1000*d.qpos[c_qadr + 1]:.1f} mm")
          if not run_reorient("yaw", index + 1, move, next_skill="roll", lateral_center=True):
            route_ok = False
            break
          executed.append("yaw")
          # The correction rotates the desired face in the symbolic frame.
          remaining = deque(plan_reorientation(cube.find_face_normal(face_color),
                                               args.prefer_reorientation, limit_yaw=True))
          continue
        lat_thresh = 0.018 if args.sprint10_roll_entry_guards else 0.022
        if ((args.sprint9_roll360_guards or args.sprint10_roll_entry_guards)
            and not args.demo_physics and action == "roll"
            and not lateral_roll360_used and abs(d.qpos[c_qadr + 1]) > lat_thresh
            and quat_to_mat(d.qpos[c_qadr + 3 : c_qadr + 7])[2, 2] >= 0.85):
          lateral_roll360_used = True
          print(f"  [Move {index + 1} {move}] Pre-Roll rollx4 centering at y={d.qpos[c_qadr+1]*1000:.1f} mm")
          if not run_four_rolls(index + 1, move, "roll"):
            route_ok = False
            break
        if (args.sprint10_roll_entry_guards and not args.demo_physics and action == "roll"
            and not roll_entry_rear_used and float(d.site_xpos[cube_sid][0]) < 0.074
            and quat_to_mat(d.qpos[c_qadr + 3 : c_qadr + 7])[2, 2] >= 0.85):
          roll_entry_rear_used = True
          print(f"  [Move {index + 1} {move}] Pre-Roll rollx4 rear-palm guard at x={d.site_xpos[cube_sid][0]*1000:.1f} mm")
          if not run_four_rolls(index + 1, move, "roll"):
            route_ok = False
            break
        if (args.turnu_roll360_recovery and not args.demo_physics
            and action in ("yaw", "yaw_neg") and not yaw_roll360_used
            and float(d.site_xpos[cube_sid][0]) < 0.074):
          yaw_roll360_used = True
          print(f"  [Move {index + 1} {move}] Pre-Yaw rollx4 forward-walk guard "
                f"(x={d.site_xpos[cube_sid][0]*1000:.1f}mm < 74mm)")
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
      if not route_ok:
        continue
      assert cube.find_face_normal(face_color) == FACE_NORMALS["U"], "Wrong layer at handoff"
      if not run_turn_u(turns, index + 1, move, wrist_roll):
        continue
      if index + 1 > most_moves_completed:
        most_moves_completed = index + 1
        best_trace = trace.copy()
      routes_used.append(tuple(executed))
      if solve_from(index + 1):
        return True
      routes_used.pop()
    return False

  def build_replan(cur_cube: RubiksCube3D):
    if cur_cube.is_solved():
      return []
    if args.robot_cost_kociemba:
      plan, _ = plan_robot_cost_kociemba(
          cur_cube, args.prefer_reorientation,
          allow_yaw_neg=args.yaw_neg_ckpt is not None,
          limit_yaw=limited_plan, swap_3yaw=swap_3yaw_plan,
      )
      return plan
    return kociemba_moves_to_plan(cur_cube, kociemba.solve(cur_cube.to_kociemba_string()).split())

  def attempt_hw_closed_loop_recovery(move_idx: int, move_str: str) -> bool:
    nonlocal key, total_steps, dropped, last_skill, recoveries_used, last_fail_kind, skill_start_time
    if (not args.hw_closed_loop_recovery or args.demo_physics or dropped
        or recoveries_used >= 3 or last_fail_kind not in ("timeout", "detent_slip")):
      return False
    fail_kind = last_fail_kind
    x_entry = float(d.site_xpos[cube_sid][0])
    y_entry = float(d.site_xpos[cube_sid][1])
    if abs(y_entry) > 0.026 or x_entry > 0.105 or x_entry < 0.060:
      print(f"  [Move {move_idx} {move_str}] Closed-loop recovery skipped: "
            f"cube near palm edge (x={x_entry*1000:.1f}mm, y={y_entry*1000:.1f}mm)")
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
    # Allow extra passive magnet settle if layer is still near the 45-deg saddle.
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
      x_cur = float(d.site_xpos[cube_sid][0])
      y_cur = float(d.site_xpos[cube_sid][1])
      # Step 2a: brief gentle finger open to let ball-core magnets snap free of finger friction.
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

      # Step 2b: if still stuck dead-center on 45-deg unstable saddle, nudge with fresh TurnU.
      u_now = float(d.qpos[u_qadr])
      nearest_ang = round(u_now / QUARTER_TURN) * QUARTER_TURN
      c_mat_now = quat_to_mat(d.qpos[c_qadr + 3 : c_qadr + 7])
      x_cur = float(d.site_xpos[cube_sid][0])
      y_cur = float(d.site_xpos[cube_sid][1])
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
          state_obs = np.concatenate([qpos_hist, act_hist, gyro_quat, [1.0, turn_time]]).astype(np.float32)
          key, ak = jax.random.split(key)
          act, _ = turn_fn({"state": jp.asarray(state_obs), "privileged_state": jp.zeros(turn_pdim)}, ak)
          act_np = np.asarray(act, dtype=np.float64)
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
          if (t_step + 1) % (gyro_period if hardware_sensors else 2) == 0:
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

    # Step 3: mid-rotation cube settle & flat-face recognition.
    cur_quat = d.qpos[c_qadr + 3 : c_qadr + 7].copy()
    q_meas = sample_ble_gyro(cur_quat)
    r_snap = nearest_cube_rot(quat_to_mat(q_meas))
    x_cur = float(d.site_xpos[cube_sid][0])
    y_cur = float(d.site_xpos[cube_sid][1])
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

    # Step 4: post-recovery positioning, lateral centering, and pose square-up.
    x_now = float(d.site_xpos[cube_sid][0])
    y_now = float(d.site_xpos[cube_sid][1])
    ori_err = quat_angle_err(d.qpos[c_qadr + 3 : c_qadr + 7], np.array([1.0, 0.0, 0.0, 0.0]))
    ok = True
    if x_now > 0.096 and y_now < -0.016:
      print(f"  [Move {move_idx} {move_str}] Closed-loop post-recovery skipped: "
            f"front-right palm edge (x={x_now*1000:.1f}mm, y={y_now*1000:.1f}mm)")
      return False
    if y_now < -0.014 and x_now >= 0.072:
      print(f"  [Move {move_idx} {move_str}] Closed-loop post-recovery Yaw lateral centering "
            f"(x={x_now*1000:.1f}mm, y={y_now*1000:.1f}mm, err={np.degrees(ori_err):.1f} deg)")
      ok = run_reorient("yaw", move_idx, move_str, next_skill="turn", lateral_center=True)
    elif ori_err > np.deg2rad(28) and 0.074 <= x_now <= 0.099:
      print(f"  [Move {move_idx} {move_str}] Closed-loop post-recovery Yaw diamond square-up "
            f"(x={x_now*1000:.1f}mm, y={y_now*1000:.1f}mm, err={np.degrees(ori_err):.1f} deg)")
      ok = run_reorient("yaw", move_idx, move_str, next_skill="turn", lateral_center=(abs(y_now) > 0.014))
    elif x_now < 0.082 or y_now > 0.014 or ori_err > np.deg2rad(args.flip_tol_deg):
      if abs(y_now) <= 0.022:
        print(f"  [Move {move_idx} {move_str}] Closed-loop post-recovery rollx4 square-up "
              f"(x={x_now*1000:.1f}mm, y={y_now*1000:.1f}mm, err={np.degrees(ori_err):.1f} deg)")
        ok = run_four_rolls(move_idx, move_str, "turn")
      elif x_now >= 0.072:
        print(f"  [Move {move_idx} {move_str}] Closed-loop post-recovery Yaw square-up "
              f"(x={x_now*1000:.1f}mm, y={y_now*1000:.1f}mm, err={np.degrees(ori_err):.1f} deg)")
        ok = run_reorient("yaw", move_idx, move_str, next_skill="turn", lateral_center=True)

    if not ok:
      if not dropped and recoveries_used < 3 and last_fail_kind in ("timeout", "detent_slip"):
        return attempt_hw_closed_loop_recovery(move_idx, move_str)
      return False

    last_fail_kind = None
    print(f"  [Closed-Loop Recovery {recoveries_used}/3] kind={fail_kind}, "
          f"Hall={snapped_turns:+d}x90 deg, x={d.site_xpos[cube_sid][0]*1000:.1f}mm, "
          f"y={d.site_xpos[cube_sid][1]*1000:.1f}mm -> replanning from true sticker state")
    return True

  def solve_closed_loop() -> bool:
    nonlocal most_moves_completed, best_trace, move_plan, last_fail_kind
    nonlocal yaw_rescue_move, roll_lateral_rescue_move
    index = 0
    total_verified = 0
    while index < len(move_plan):
      move, face_color, turns = move_plan[index]
      limited = args.limit_yaw_routes and not args.demo_physics
      route = next(reorientation_routes(
          cube.find_face_normal(face_color), args.prefer_reorientation,
          allow_yaw_neg=args.yaw_neg_ckpt is not None, limit_yaw=limited,
          swap_3yaw=(args.swap_3yaw_route and not args.demo_physics),
      ))
      if route:
        print(f"  [Move {index + 1} {move}] Reorientation route: {' '.join(route)}")
      wrist_roll = route == ("roll",) and d.site_xpos[cube_sid][0] < ROLL_SETTLE_MIN_X
      route_ok = True
      remaining = deque(route)
      executed = []
      centered = False
      yaw_roll360_used = False
      lateral_roll360_used = False
      roll_entry_rear_used = False
      yaw_rescue_move = None
      roll_lateral_rescue_move = None
      last_fail_kind = None
      while remaining:
        action = remaining.popleft()
        if limited and action == "roll" and not centered and abs(d.qpos[c_qadr + 1]) > 0.024:
          centered = True
          if not run_reorient("yaw", index + 1, move, next_skill="roll", lateral_center=True):
            route_ok = False
            break
          executed.append("yaw")
          remaining = deque(plan_reorientation(cube.find_face_normal(face_color),
                                               args.prefer_reorientation, limit_yaw=True))
          continue
        lat_thresh = 0.018 if args.sprint10_roll_entry_guards else 0.022
        if ((args.sprint9_roll360_guards or args.sprint10_roll_entry_guards)
            and not args.demo_physics and action == "roll"
            and not lateral_roll360_used and abs(d.qpos[c_qadr + 1]) > lat_thresh
            and quat_to_mat(d.qpos[c_qadr + 3 : c_qadr + 7])[2, 2] >= 0.85):
          lateral_roll360_used = True
          if float(d.qpos[c_qadr + 1]) < -0.018 and float(d.site_xpos[cube_sid][0]) >= 0.072:
            print(f"  [Move {index + 1} {move}] Pre-Roll Yaw lateral centering at y={d.qpos[c_qadr+1]*1000:.1f} mm")
            if not run_reorient("yaw", index + 1, move, next_skill="roll", lateral_center=True):
              route_ok = False
              break
            executed.append("yaw")
            remaining = deque(next(reorientation_routes(
                cube.find_face_normal(face_color), args.prefer_reorientation,
                allow_yaw_neg=args.yaw_neg_ckpt is not None, limit_yaw=limited,
                swap_3yaw=(args.swap_3yaw_route and not args.demo_physics),
            )))
            continue
          print(f"  [Move {index + 1} {move}] Pre-Roll rollx4 centering at y={d.qpos[c_qadr+1]*1000:.1f} mm")
          if not run_four_rolls(index + 1, move, "roll"):
            route_ok = False
            break
        if (args.sprint10_roll_entry_guards and not args.demo_physics and action == "roll"
            and not roll_entry_rear_used and float(d.site_xpos[cube_sid][0]) < 0.074
            and quat_to_mat(d.qpos[c_qadr + 3 : c_qadr + 7])[2, 2] >= 0.85):
          roll_entry_rear_used = True
          print(f"  [Move {index + 1} {move}] Pre-Roll rollx4 rear-palm guard at x={d.site_xpos[cube_sid][0]*1000:.1f} mm")
          if not run_four_rolls(index + 1, move, "roll"):
            route_ok = False
            break
        if (args.turnu_roll360_recovery and not args.demo_physics
            and action in ("yaw", "yaw_neg") and not yaw_roll360_used
            and float(d.site_xpos[cube_sid][0]) < 0.074):
          yaw_roll360_used = True
          print(f"  [Move {index + 1} {move}] Pre-Yaw rollx4 forward-walk guard "
                f"(x={d.site_xpos[cube_sid][0]*1000:.1f}mm < 74mm)")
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
  if args.roll_handoff_dir is not None and roll_handoffs:
    qpos, qvel, ctrl, source = map(np.asarray, zip(*roll_handoffs))
    args.roll_handoff_dir.mkdir(parents=True, exist_ok=True)
    path = args.roll_handoff_dir / f"seed_{args.seed}.npz"
    temp_path = path.with_suffix(".tmp.npz")
    np.savez(temp_path, qpos68=qpos[:, :68], ctrl8=ctrl, pos3=qpos[:, c_qadr:c_qadr+3],
             cube_quat=qpos[:, c_qadr+3:c_qadr+7], hinge=qpos[:, u_qadr], qvel=qvel, source=source)
    temp_path.replace(path)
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

  if case is not None:
    case.update(status="PASS" if solved else "FAIL", sim_time=total_steps * 0.05,
                peak_twist_deg=float(np.degrees(max_cardinal_twist)), summary=summary,
                drops=int(dropped), retries=retries_used)
  if not args.no_video:
    out = args.out if solved else args.out.with_stem(f"{args.out.stem}_incomplete")
    frame_count = write_rollout(m, sticker_ids, trace, out)
    print(f"Saved solve video ({frame_count} frames @ 20 fps) to: {out}")
  return solved


if __name__ == "__main__":
  raise SystemExit(0 if main() else 1)
