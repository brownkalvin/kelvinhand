"""Solve a simulated Rubik's Cube with Kociemba and learned hand primitives."""

import argparse
from collections import deque
from itertools import product
from pathlib import Path
import tempfile
from typing import Dict, List, Tuple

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
# Among equally short routes, favor the roll skill to avoid long yaw chains.
ORIENTATION_ACTIONS = {"roll": RX_CW_90, "yaw": RZ_CCW_90}
ROOT = Path(__file__).resolve().parent
ROLL_RUN = ROOT / "logs/AmazingHandCubeReorient-20261214-141830-reorient-roll90-warmstart.hA5lOZs7"
YAW_RUN = ROOT / "/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261214-150121-flipYawReal_15m/checkpoints/000015728640"


def plan_reorientation(face_normal: Tuple[int, int, int]) -> Tuple[str, ...]:
  """Find a shortest sequence of positive yaw and roll turns that raises the face."""
  queue = deque([(face_normal, ())])
  seen = {face_normal}
  while queue:
    normal, actions = queue.popleft()
    if normal == FACE_NORMALS["U"]:
      return actions
    for name, rotation in ORIENTATION_ACTIONS.items():
      new_normal = tuple(int(value) for value in rotation @ normal)
      if new_normal not in seen:
        seen.add(new_normal)
        queue.append((new_normal, (*actions, name)))
  raise ValueError(f"Cannot plan a reorientation for face normal {face_normal}")


def reorientation_routes(face_normal: Tuple[int, int, int]):
  """Try the shortest route first, then nearby routes with different grasps."""
  shortest = plan_reorientation(face_normal)
  yield shortest
  for length in range(len(shortest), len(shortest) + 3):
    for route in product(ORIENTATION_ACTIONS, repeat=length):
      if route == shortest:
        continue
      normal = face_normal
      for action in route:
        normal = tuple(ORIENTATION_ACTIONS[action] @ normal)
      if normal == FACE_NORMALS["U"]:
        yield route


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



def score_rot_u_route(start_cube: RubiksCube3D, moves: list[str], w_rot: float = 1.0, w_u: float = 1.0) -> tuple[float, int, int, int]:
  c = RubiksCube3D()
  c.stickers = dict(start_cube.stickers)
  rot_steps = 0
  u_turns = 0
  for mv in moves:
    face_color = c.stickers[(FACE_NORMALS[mv[0]], FACE_NORMALS[mv[0]])]
    sfx = mv[1:] if len(mv) > 1 else ""
    n_ccw = 3 if sfx == "" else (2 if sfx == "2" else 1)
    u_turns += n_ccw
    cur_norm = c.find_face_normal(face_color)
    rot_steps += len(plan_reorientation(cur_norm))
    R_to_top = next(R for R in CUBE_ROTS if tuple(int(v) for v in (R @ cur_norm)) == (0, 0, 1))
    c.rotate_whole(R_to_top)
    c.turn_top_ccw90(n_ccw)
  return w_rot * rot_steps + w_u * u_turns + 1e-3 * len(moves), rot_steps, u_turns, len(moves)


def select_min_rot_u_route(start_cube: RubiksCube3D, default_moves: list[str], beam_depth: int = 2, beam_width: int = 8) -> list[str]:
  if not default_moves:
    return []
  candidates = [list(default_moves)]
  beam = [([], RubiksCube3D())]
  beam[0][1].stickers = dict(start_cube.stickers)
  faces = ["U", "R", "F", "D", "L", "B"]
  suffixes = ["", "'", "2"]
  for _ in range(beam_depth):
    nxt_beam = []
    for prefix, cur_c in beam:
      last_f = prefix[-1][0] if prefix else None
      for f in faces:
        if f == last_f:
          continue
        for sfx in suffixes:
          mv = f + sfx
          nc = RubiksCube3D()
          nc.stickers = dict(cur_c.stickers)
          nc.apply_face_move_symbolic(mv)
          npref = prefix + [mv]
          if nc.is_solved():
            candidates.append(npref)
          else:
            try:
              candidates.append(npref + kociemba.solve(nc.to_kociemba_string()).split())
            except Exception:
              pass
          nxt_beam.append((npref, nc))
    beam = nxt_beam[:beam_width]
  best_seq = list(default_moves)
  best_score = score_rot_u_route(start_cube, best_seq)
  seen = {tuple(best_seq)}
  for seq in candidates:
    t = tuple(seq)
    if t in seen:
      continue
    seen.add(t)
    sc = score_rot_u_route(start_cube, seq)
    if sc < best_score:
      best_score = sc
      best_seq = seq
  return best_seq


def resolve_ckpt(folder: Path) -> Path:
  if (folder / "_METADATA").exists() or (folder / "manifest.ocdbt").exists():
    return folder
  subs = sorted(p for p in folder.glob("0*") if p.is_dir())
  if not subs:
    raise FileNotFoundError(f"No checkpoint subdirectory found in {folder}")
  return subs[-1]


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


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--scramble", type=str, default="U' R F'", help="Space-separated scramble moves")
  parser.add_argument("--random_moves", type=int, default=0, help="If >0, generate a random N-move scramble")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--k_detent", type=float, default=0.006, help="GAN i4 Leap magnet strength (N*m)")
  parser.add_argument("--keep-middle", action="store_true", help="Keep middle finger collisions enabled during roll")
  parser.add_argument("--unified-friction", type=float, default=0.0, help="If >0, use one constant cube sliding friction for all moves")
  parser.add_argument("--unlock-hinge", action="store_true", help="Never hard-lock layer_hinge; use split cube + magnetic detents always")
  parser.add_argument("--hinge-frictionloss", type=float, default=0.0, help="Add GAN i4 Leap spring/core frictionloss (N*m) on layer_hinge")
  parser.add_argument("--flip_tol_deg", type=float, default=20.0, help="Roll/yaw settling tolerance (deg)")
  parser.add_argument("--max_flip_steps", type=int, default=320, help="Max 20Hz steps per flip (16s)")
  parser.add_argument("--max_turn_steps", type=int, default=200, help="Max 20Hz steps per +90 turn (10s)")
  parser.add_argument("--route-retries", type=int, default=0, help="Extra routes to test in simulation if the first route stalls")
  parser.add_argument("--out", type=Path, default=ROOT / "logs/solve_3turn_recovered.mp4")
  parser.add_argument("--no-video", action="store_true", help="Run physics without rendering")
  parser.add_argument("--reorient_ckpt", type=Path, default=ROLL_RUN / "checkpoints/000005242880")
  parser.add_argument("--yaw_ckpt", type=Path, default=YAW_RUN / "checkpoints/000026214400")
  parser.add_argument("--turnu_ckpt", type=Path, default=ROOT / "kelvinhand/checkpoints/turnU_dr_292m")
  args = parser.parse_args()
  if not 0.0 < args.flip_tol_deg < 45.0:
    parser.error("--flip_tol_deg must be greater than 0 and less than 45")
  if args.route_retries < 0:
    parser.error("--route-retries must be nonnegative")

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

  # Solve via Kociemba
  koci_str = cube.to_kociemba_string()
  raw_solution = [] if cube.is_solved() else select_min_rot_u_route(cube, kociemba.solve(koci_str).split())
  # Record each move by its center-sticker color so it stays invariant as the cube flips in hand
  move_plan = []
  for mv in raw_solution:
    face_color = cube.stickers[(FACE_NORMALS[mv[0]], FACE_NORMALS[mv[0]])]
    suffix = mv[1:] if len(mv) > 1 else ""
    n_ccw = 3 if suffix == "" else (2 if suffix == "2" else 1)
    move_plan.append((mv, face_color, n_ccw))

  print(f"Scramble ({len(scramble)}): {' '.join(scramble)}")
  print(f"Kociemba ({len(raw_solution)}): {' '.join(raw_solution)}")

  # Load MuJoCo scene
  xml_path = consts.ROOT_PATH / "xmls/scene_mjx_rubiks_U.xml"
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
  m.opt.ccd_iterations = 10
  d = mujoco.MjData(m)
  gmap = build_sticker_geom_map(m)
  mujoco.mj_resetDataKeyframe(m, d, 0)
  sync_mujoco_stickers(m, gmap, cube)
  mujoco.mj_forward(m, d)

  hand_qids = np.array([m.jnt_qposadr[m.joint(n).id] for n in consts.JOINT_NAMES])
  c_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
  c_qadr, c_dadr = int(m.jnt_qposadr[c_jid]), int(m.jnt_dofadr[c_jid])
  u_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "layer_hinge")
  u_qadr, u_dadr = int(m.jnt_qposadr[u_jid]), int(m.jnt_dofadr[u_jid])
  palm_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")
  cube_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "cube_center")
  lowers = m.actuator_ctrlrange[:, 0].copy()
  uppers = m.actuator_ctrlrange[:, 1].copy()
  hinge_lock = m.equality("lock_top_layer").id
  whole_cube = m.geom("whole_cube_collision").id
  split_cube = [m.geom(name).id for name in ("cube", "cube_layer_geom")]
  middle_fingers = [m.geom(f"f{i}_mid_col").id for i in range(1, 5)]
  default_contype = m.geom_contype.copy()
  default_conaffinity = m.geom_conaffinity.copy()

  flip_ckpt = resolve_ckpt(args.reorient_ckpt.resolve())
  yaw_ckpt = resolve_ckpt(args.yaw_ckpt.resolve())
  turn_ckpt = resolve_ckpt(args.turnu_ckpt.resolve())
  print(f"Loading roll policy: {flip_ckpt}")
  flip_fn, flip_sdim, flip_pdim = load_brax_policy(flip_ckpt)
  flip_hlen = (flip_sdim - 16) // 17
  assert 16 + 17 * flip_hlen == flip_sdim, f"Unexpected Flip obs dim {flip_sdim}"
  print(f"Loading yaw policy: {yaw_ckpt}")
  yaw_fn, yaw_sdim, yaw_pdim = load_brax_policy(yaw_ckpt)
  assert yaw_sdim == 54, f"Unexpected yaw obs dim {yaw_sdim}"

  print(f"Loading TurnU policy: {turn_ckpt}")
  turn_fn, turn_sdim, turn_pdim = load_brax_policy(turn_ckpt)
  assert turn_sdim == 54, f"Unexpected TurnU obs dim {turn_sdim}"
  print(f"  TurnU obs={turn_sdim}")

  # Warm up JIT
  key = jax.random.PRNGKey(args.seed)
  _ = flip_fn({"state": jp.zeros(flip_sdim), "privileged_state": jp.zeros(flip_pdim)}, key)
  _ = yaw_fn({"state": jp.zeros(yaw_sdim), "privileged_state": jp.zeros(yaw_pdim)}, key)
  _ = turn_fn({"state": jp.zeros(turn_sdim), "privileged_state": jp.zeros(turn_pdim)}, key)

  sticker_ids = np.array(list(gmap.values()))
  trace = []
  total_steps = 0
  dropped = False

  def capture(hud1: str, hud2: str, repetitions: int = 1):
    if not args.no_video:
      trace.append((d.qpos.copy(), m.geom_rgba[sticker_ids].copy(), hud1, hud2, repetitions))

  def is_dropped() -> bool:
    cpos = d.site_xpos[cube_sid]
    ppos = d.site_xpos[palm_sid]
    return bool(cpos[2] < -0.02 or np.linalg.norm(cpos - ppos) > 0.16 or np.any(np.isnan(d.qpos)))

  def set_contact_mode(mode: str):
    # Use the solid contact envelope for whole-cube primitives and the two
    # physical layer colliders for TurnU. Keep the same hand and cube state.
    m.geom_contype[:] = default_contype
    m.geom_conaffinity[:] = default_conaffinity
    use_split = (mode == "turn") or args.unlock_hinge
    disabled = [whole_cube] if use_split else split_cube
    if mode == "roll" and not args.keep_middle:
      disabled = [*disabled, *middle_fingers]
    m.geom_contype[disabled] = 0
    m.geom_conaffinity[disabled] = 0
    if args.unified_friction > 0.0:
      m.geom_friction[whole_cube, :2] = (args.unified_friction, 0.05)
      for g in split_cube:
        m.geom_friction[g, :2] = (args.unified_friction, 0.05)
    else:
      m.geom_friction[whole_cube, :2] = (0.15, 0.005) if mode == "yaw" else (0.30, 0.05)
    if args.hinge_frictionloss > 0.0:
      m.dof_frictionloss[u_dadr] = args.hinge_frictionloss
    d.eq_active[hinge_lock] = not use_split
    d.qfrc_applied[u_dadr] = 0.0
    mujoco.mj_forward(m, d)

  def step_with_detent(nstep: int = 10):
    if args.unlock_hinge or not bool(d.eq_active[hinge_lock]):
      for _ in range(nstep):
        theta = float(d.qpos[u_qadr])
        d.qfrc_applied[u_dadr] = -args.k_detent * (0.75 * np.sin(4.0 * theta) + 0.25 * np.sin(8.0 * theta))
        mujoco.mj_step(m, d)
    else:
      d.qfrc_applied[u_dadr] = 0.0
      mujoco.mj_step(m, d, nstep=nstep)
    mujoco.mj_forward(m, d)

  def reindex_cube_to_identity(rotation: np.ndarray):
    """Seamless 90-deg symmetry re-indexing: preserves exact world pose & visuals while resetting quat near I."""
    q_cur = d.qpos[c_qadr + 3 : c_qadr + 7].copy()
    R_world = quat_to_mat(q_cur)
    R_resid = R_world @ rotation.T
    q_resid = mat_to_quat(R_resid)

    # Rotate 54 stickers by R_snap and body-local angular velocity by R_snap
    cube.rotate_whole(rotation)
    sync_mujoco_stickers(m, gmap, cube)
    d.qpos[c_qadr + 3 : c_qadr + 7] = q_resid
    d.qvel[c_dadr + 3 : c_dadr + 6] = rotation @ d.qvel[c_dadr + 3 : c_dadr + 6]
    mujoco.mj_forward(m, d)

  def run_reorient(mode: str, move_idx: int, move_str: str) -> bool:
    nonlocal key, total_steps, dropped
    set_contact_mode(mode)
    rotation = ORIENTATION_ACTIONS[mode]
    goal_quat = mat_to_quat(rotation)
    cur_quat = d.qpos[c_qadr + 3 : c_qadr + 7].copy()
    hand_q = d.qpos[hand_qids].copy()
    motor_targets = np.clip(d.ctrl.copy(), lowers, uppers)
    qpos_err_hist = np.tile(hand_q - motor_targets, flip_hlen)
    cpos_err = d.site_xpos[palm_sid] - d.qpos[c_qadr : c_qadr + 3]
    cpos_err_hist = np.tile(cpos_err, flip_hlen)
    xmat_diff = quat_to_mat(quat_mul(cur_quat, quat_inv(goal_quat))).ravel()[3:]
    cori_err_hist = np.tile(xmat_diff, flip_hlen)
    last_act = np.zeros(8, dtype=np.float32)
    qpos_hist = np.tile(hand_q, 3)
    act_hist = np.zeros(24, dtype=np.float64)
    gyro_quat = cur_quat

    tol_rad = np.deg2rad(args.flip_tol_deg)
    settled = 0
    closest = np.inf
    policy_fn, priv_dim = (flip_fn, flip_pdim) if mode == "roll" else (yaw_fn, yaw_pdim)
    for step in range(args.max_flip_steps):
      if mode == "roll":
        state_obs = np.concatenate([hand_q, qpos_err_hist, cpos_err_hist, cori_err_hist, last_act])
      else:
        relative = quat_to_mat(quat_mul(gyro_quat, quat_inv(goal_quat))).ravel()[3:]
        state_obs = np.concatenate([qpos_hist, act_hist, relative])
      key, ak = jax.random.split(key)
      act, _ = policy_fn({"state": jp.asarray(state_obs, dtype=jp.float32), "privileged_state": jp.zeros(priv_dim)}, ak)
      act_np = np.asarray(act, dtype=np.float64)

      if mode == "roll":
        motor_targets = np.clip(motor_targets + act_np * 0.5, lowers, uppers)
      else:
        targets = np.clip(motor_targets + act_np * 0.45, lowers, uppers)
        motor_targets = 0.85 * targets + 0.15 * motor_targets
      d.ctrl[:] = motor_targets
      step_with_detent(10)
      total_steps += 1

      hand_q = d.qpos[hand_qids].copy()
      cur_quat = d.qpos[c_qadr + 3 : c_qadr + 7].copy()
      cpos_err = d.site_xpos[palm_sid] - d.qpos[c_qadr : c_qadr + 3]
      xmat_diff = quat_to_mat(quat_mul(cur_quat, quat_inv(goal_quat))).ravel()[3:]

      qpos_err_hist = np.roll(qpos_err_hist, 8)
      qpos_err_hist[:8] = hand_q - motor_targets
      cpos_err_hist = np.roll(cpos_err_hist, 3)
      cpos_err_hist[:3] = cpos_err
      cori_err_hist = np.roll(cori_err_hist, 6)
      cori_err_hist[:6] = xmat_diff
      last_act = act_np
      qpos_hist = np.concatenate([hand_q, qpos_hist[:-8]])
      act_hist = np.concatenate([act_np, act_hist[:-8]])
      if (step + 1) % 2 == 0:
        gyro_quat = cur_quat

      error = quat_angle_err(cur_quat, goal_quat)
      closest = min(error, closest)
      hud1 = f"Move {move_idx}/{len(move_plan)}: {move_str}  |  {mode.upper()} +90 deg"
      hud2 = f"Orientation error {np.degrees(error):.1f} deg  |  Sim time {total_steps * 0.05:.1f}s"
      capture(hud1, hud2)

      if is_dropped():
        dropped = True
        print(f"  [Move {move_idx} {move_str}] DROPPED during {mode} at step {step}")
        return False

      speed = np.linalg.norm(d.qvel[c_dadr + 3 : c_dadr + 6])
      u_twist = abs(float(d.qpos[u_qadr]))
      settled = settled + 1 if (error <= tol_rad and speed <= 2.2 and u_twist <= np.deg2rad(15.0)) else 0
      if settled >= 2:
        reindex_cube_to_identity(rotation)
        print(f"  [Move {move_idx} {move_str}] {mode.upper()} OK in {(step+1)*0.05:.2f}s (err={np.degrees(error):.1f} deg)")
        return True

    print(f"  [Move {move_idx} {move_str}] {mode.upper()} TIMEOUT (closest error={np.degrees(closest):.1f} deg)")
    return False

  def run_turn_u(n_ccw: int, move_idx: int, move_str: str) -> bool:
    nonlocal key, total_steps, dropped
    alignment_tol = np.deg2rad(args.flip_tol_deg)
    cube_quat = d.qpos[c_qadr + 3 : c_qadr + 7]
    if quat_angle_err(cube_quat, np.array([1.0, 0.0, 0.0, 0.0])) > alignment_tol:
      print(f"  [Move {move_idx} {move_str}] Whole-cube pose outside TurnU handoff tolerance")
      return False
    set_contact_mode("turn")

    hand_q = d.qpos[hand_qids].copy()
    motor_targets = np.clip(d.ctrl.copy(), lowers, uppers)
    qpos_hist = np.tile(hand_q, 3)
    act_hist = np.zeros(24, dtype=np.float64)
    gyro_quat = d.qpos[c_qadr + 3 : c_qadr + 7].copy()

    step_num = 0
    for turn_i in range(n_ccw):
      target_ang = (turn_i + 1) * (np.pi / 2.0)
      settle_steps = 0
      turn_step = 0
      done_this_turn = False

      for _ in range(args.max_turn_steps):
        turn_time = float(np.clip(turn_step / 100.0, 0.0, 1.0))
        state_obs = np.concatenate([qpos_hist, act_hist, gyro_quat, [1.0, turn_time]]).astype(np.float32)
        key, ak = jax.random.split(key)
        act, _ = turn_fn({"state": jp.asarray(state_obs), "privileged_state": jp.zeros(turn_pdim)}, ak)
        act_np = np.asarray(act, dtype=np.float64)

        # TurnU action update: action_scale=0.45, ema_alpha=0.85
        mt_new = np.clip(motor_targets + act_np * 0.45, lowers, uppers)
        motor_targets = 0.85 * mt_new + 0.15 * motor_targets
        d.ctrl[:] = motor_targets

        step_with_detent(10)
        step_num += 1
        turn_step += 1
        total_steps += 1

        hand_q = d.qpos[hand_qids].copy()
        qpos_hist = np.concatenate([hand_q, qpos_hist[:-8]])
        act_hist = np.concatenate([act_np, act_hist[:-8]])
        if step_num % 2 == 0:
          gyro_quat = d.qpos[c_qadr + 3 : c_qadr + 7].copy()

        u_ang = float(d.qpos[u_qadr])
        u_vel = float(d.qvel[u_dadr])
        in_win = abs(u_ang - target_ang) <= 0.18
        is_slow = abs(u_vel) <= 1.2
        settle_steps = settle_steps + 1 if (in_win and is_slow) else 0

        hud1 = f"Move {move_idx}/{len(move_plan)}: {move_str}  |  Mode: TURN U ({turn_i+1}/{n_ccw} x +90 deg)"
        hud2 = f"U angle: {np.degrees(u_ang):5.1f} / {np.degrees(target_ang):.0f} deg  |  Sim time: {total_steps * 0.05:5.1f}s"
        capture(hud1, hud2)

        if is_dropped():
          dropped = True
          print(f"  [Move {move_idx} {move_str}] DROPPED during TurnU ({turn_i+1}/{n_ccw})!")
          return False

        if settle_steps >= 6:
          print(f"    Hinge settled at {np.degrees(u_ang):.1f} deg for target {np.degrees(target_ang):.0f} deg")
          done_this_turn = True
          break

      if not done_this_turn:
        print(f"  [Move {move_idx} {move_str}] TURN U TIMEOUT at turn {turn_i+1}/{n_ccw} (ang={np.degrees(d.qpos[u_qadr]):.1f} deg)")
        return False

    cube_quat = d.qpos[c_qadr + 3 : c_qadr + 7]
    rotation = nearest_cube_rot(quat_to_mat(cube_quat))
    error = quat_angle_err(cube_quat, mat_to_quat(rotation))
    if tuple(rotation[:, 2]) != FACE_NORMALS["U"] or error > alignment_tol:
      print(f"  [Move {move_idx} {move_str}] Cube lost its settled top-face pose during TurnU")
      return False

    # Advance the stickers only after the hinge settles at the measured target.
    cube.turn_top_ccw90(n_ccw)
    d.qpos[u_qadr] = 0.0
    d.qvel[u_dadr] = 0.0
    d.qfrc_applied[u_dadr] = 0.0
    reindex_cube_to_identity(rotation)
    print(f"  [Move {move_idx}/{len(move_plan)} {move_str}] TURN U x{n_ccw} OK in {step_num*0.05:.2f}s")
    return True

  routes_used = []
  retries_used = 0
  best_trace = []
  most_moves_completed = 0

  def solve_from(index: int) -> bool:
    nonlocal key, total_steps, dropped, retries_used, best_trace, most_moves_completed
    if index == len(move_plan):
      return cube.is_solved()

    move, face_color, turns = move_plan[index]
    routes = reorientation_routes(cube.find_face_normal(face_color))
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
      if not all(run_reorient(action, index + 1, move) for action in route):
        continue
      assert cube.find_face_normal(face_color) == FACE_NORMALS["U"], "Wrong layer at handoff"
      if not run_turn_u(turns, index + 1, move):
        continue
      if index + 1 > most_moves_completed:
        most_moves_completed = index + 1
        best_trace = trace.copy()
      routes_used.append(route)
      if solve_from(index + 1):
        return True
      routes_used.pop()
    return False

  set_contact_mode("yaw")
  capture(f"Scramble: {' '.join(scramble)}", f"Kociemba plan ({len(move_plan)} moves): {' '.join(raw_solution)}", 24)
  best_trace = trace.copy()
  solved = solve_from(0)
  if solved:
    capture("Cube solved", f"{len(move_plan)} face moves  |  Sim time {total_steps * 0.05:.1f}s  |  0 drops", 40)
    print(f"\n=== FULL SOLVE SUCCEEDED! ({len(move_plan)} moves in {total_steps * 0.05:.1f}s sim time, 0 drops) ===")
    if retries_used:
      print(f"Tested {retries_used} alternate routes during simulated planning.")
    print("Executed reorientation routes:")
    for (move, _, _), route in zip(move_plan, routes_used):
      print(f"  {move}: {' '.join(route) or 'face already up'}")
  else:
    print(f"\n=== SOLVE INCOMPLETE ({most_moves_completed}/{len(move_plan)} moves verified, {retries_used} alternate routes tried) ===")
    trace = best_trace
    if trace:
      pos, colors, _, _, _ = trace[-1]
      trace.append((pos, colors, "Solve incomplete", f"{most_moves_completed}/{len(move_plan)} moves verified", 40))

  if not args.no_video:
    out = args.out if solved else args.out.with_stem(f"{args.out.stem}_incomplete")
    frame_count = write_rollout(m, sticker_ids, trace, out)
    print(f"Saved solve video ({frame_count} frames @ 20 fps) to: {out}")
  return solved


if __name__ == "__main__":
  raise SystemExit(0 if main() else 1)
