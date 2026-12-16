"""Precompute settled 68-DOF reset banks for Roll, Yaw, and TurnU."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from mujoco_playground import registry
from mujoco_playground._src.manipulation.amazing_hand import amazing_hand_constants as consts
from mujoco_playground._src.manipulation.amazing_hand import hardware

AMAZING_HAND_DIR = Path(
    "/home/kelga/robotics/mujoco_playground/rss2025/mujoco_playground/_src/manipulation/amazing_hand"
)


def axis_angle_to_quat(axis: np.ndarray, angle: float) -> np.ndarray:
  axis = axis / (np.linalg.norm(axis) + 1e-12)
  half = 0.5 * angle
  return np.array([np.cos(half), *(axis * np.sin(half))], dtype=np.float64)


def settle_empty_hand(m: mujoco.MjModel, ctrl: np.ndarray, cube_qadr: int, nstep: int = 200) -> np.ndarray:
  d = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d, 0)
  d.qpos[cube_qadr : cube_qadr + 3] = (0.3, 0.0, 0.2)
  d.ctrl[:] = ctrl
  mujoco.mj_step(m, d, nstep=nstep)
  return d.qpos[:68].copy()


def build_roll_bank(
    target_n: int = 1024,
    max_candidates: int = 4000,
    max_twist_deg: float = 2.5,
    u_init_rad: float = 0.03,
    seed: int = 2026,
    out_path: Path | None = None,
    *,
    turn_u: bool = False,
    turn_min_x: float = 0.080,
):
  env_name = "AmazingHandCubeTurnUReal" if turn_u else "AmazingHandCubeRoll90ZeroCam"
  env = registry.load(env_name, config_overrides={"impl": "jax", "spawn_table": ""})
  m = env.mj_model
  hardware.configure_nominal(m)
  m.geom_friction[m.geom("cube").id, 0] = 0.55
  m.geom_friction[m.geom("cube_layer_geom").id, 0] = 0.55
  m.geom_margin[:] = 0.004
  d = mujoco.MjData(m)

  home_ctrl = m.keyframe("home").ctrl.copy()
  lowers = m.actuator_ctrlrange[:, 0].copy()
  uppers = m.actuator_ctrlrange[:, 1].copy()
  cube_qadr = int(m.jnt_qposadr[m.joint("cube_freejoint").id])
  u_qadr = int(m.jnt_qposadr[m.joint("layer_hinge").id])
  u_dadr = int(m.jnt_dofadr[m.joint("layer_hinge").id])
  cube_geoms = {m.geom("cube").id, m.geom("cube_layer_geom").id}

  rng = np.random.default_rng(seed)
  home_q68, home_c8 = [], []
  open_q68, open_c8 = [], []
  splay_base = np.array([-0.85, 0.85] * 4, dtype=np.float64)

  for _ in range(16):
    c = np.clip(home_ctrl + 0.03 * rng.normal(size=consts.NU), lowers, uppers)
    home_c8.append(c)
    home_q68.append(settle_empty_hand(m, c, cube_qadr))
  for _ in range(16):
    c = np.clip(splay_base + 0.08 * rng.normal(size=consts.NU), lowers, uppers)
    open_c8.append(c)
    open_q68.append(settle_empty_hand(m, c, cube_qadr))

  max_twist_rad = np.deg2rad(max_twist_deg)

  def test_candidate(q68: np.ndarray, c8: np.ndarray, pos: np.ndarray, min_clear: float = 0.0005) -> bool:
    for u0 in (u_init_rad, -u_init_rad):
      d.qpos[:68] = q68
      d.qvel[:] = 0.0
      d.ctrl[:] = c8
      q_start = axis_angle_to_quat(rng.normal(size=3), rng.uniform(-0.12, 0.12))
      d.qpos[cube_qadr : cube_qadr + 3] = pos
      d.qpos[cube_qadr + 3 : cube_qadr + 7] = q_start
      d.qpos[u_qadr] = u0
      mujoco.mj_forward(m, d)
      for i in range(d.ncon):
        ct = d.contact[i]
        if (ct.geom1 in cube_geoms) ^ (ct.geom2 in cube_geoms):
          other = m.geom(ct.geom2 if ct.geom1 in cube_geoms else ct.geom1).name
          if other.startswith("f") and ct.dist < min_clear:
            return False
      peak = abs(u0)
      for _ in range(200):
        th = float(d.qpos[u_qadr])
        d.qfrc_applied[u_dadr] = -0.003 * (0.75 * np.sin(4.0 * th) + 0.25 * np.sin(8.0 * th))
        mujoco.mj_step(m, d)
        ang = abs(float(d.qpos[u_qadr]))
        if ang > peak:
          peak = ang
          if peak >= max_twist_rad:
            return False
      if float(d.qpos[cube_qadr + 2]) <= 0.026:
        return False
    return True

  out_q68, out_c8, out_pos = [], [], []
  n_home = 0
  n_open = 0

  for attempt in range(max_candidates):
    if len(out_pos) >= target_n:
      break
    rx = rng.uniform(turn_min_x if turn_u else 0.078, 0.098)
    ry = rng.uniform(-0.012, 0.012 if turn_u else 0.014)
    if rng.random() < 0.40:
      rz = rng.uniform(0.0295, 0.0330)
    else:
      rz = rng.uniform(0.0450, 0.0500 if turn_u else 0.0510)
    pos = np.array([rx, ry, rz], dtype=np.float64)

    oi = int(rng.integers(0, 16))
    if turn_u and attempt % 2:
      if test_candidate(home_q68[oi], home_c8[oi], pos, min_clear=0.002):
        out_q68.append(home_q68[oi])
        out_c8.append(home_c8[oi])
        out_pos.append(pos)
        n_home += 1
        continue
    if test_candidate(open_q68[oi], open_c8[oi], pos, min_clear=0.002):
      out_q68.append(open_q68[oi])
      out_c8.append(open_c8[oi])
      out_pos.append(pos)
      n_open += 1

  q68_arr = np.asarray(out_q68, dtype=np.float32)
  c8_arr = np.asarray(out_c8, dtype=np.float32)
  pos_arr = np.asarray(out_pos, dtype=np.float32)

  if out_path is None:
    out_path = AMAZING_HAND_DIR / ("turn_u_reset_bank.npz" if turn_u else "roll90_reset_bank.npz")
  if not len(pos_arr):
    raise RuntimeError(f"No valid reset-bank entries for {env_name}")
  np.savez(out_path, qpos68=q68_arr, ctrl8=c8_arr, pos3=pos_arr)
  print(
      f"Saved {env_name} reset bank: N={len(pos_arr)} (home={n_home}, open={n_open}) to {out_path}"
  )
  if len(pos_arr):
    print(
        f"  x=[{pos_arr[:,0].min():.4f}, {pos_arr[:,0].max():.4f}], "
        f"y=[{pos_arr[:,1].min():.4f}, {pos_arr[:,1].max():.4f}], "
        f"z=[{pos_arr[:,2].min():.4f}, {pos_arr[:,2].max():.4f}], "
        f"count(x<0.084)={int((pos_arr[:,0] < 0.084).sum())}"
    )


def build_yaw_bank(seed: int = 2027, out_path: Path | None = None):
  env = registry.load("AmazingHandCubeFlipYawReal", config_overrides={"impl": "jax", "hand_bank": ""})
  m = env.mj_model
  hardware.configure_nominal(m)
  home_ctrl = m.keyframe("home").ctrl.copy()
  lowers = m.actuator_ctrlrange[:, 0].copy()
  uppers = m.actuator_ctrlrange[:, 1].copy()
  cube_qadr = int(m.jnt_qposadr[m.joint("cube_freejoint").id])

  rng = np.random.default_rng(seed)
  home_q68, home_c8 = [], []
  open_q68, open_c8 = [], []
  open_base = np.array([-0.88, 0.88] * 4, dtype=np.float64)

  for _ in range(16):
    c = np.clip(home_ctrl + 0.05 * rng.normal(size=consts.NU), lowers, uppers)
    home_c8.append(c)
    home_q68.append(settle_empty_hand(m, c, cube_qadr))
  for _ in range(16):
    c = np.clip(open_base + 0.08 * rng.normal(size=consts.NU), lowers, uppers)
    open_c8.append(c)
    open_q68.append(settle_empty_hand(m, c, cube_qadr))

  if out_path is None:
    out_path = AMAZING_HAND_DIR / "yaw_hand_bank.npz"
  np.savez(
      out_path,
      home_qpos68=np.asarray(home_q68, dtype=np.float32),
      home_ctrl8=np.asarray(home_c8, dtype=np.float32),
      open_qpos68=np.asarray(open_q68, dtype=np.float32),
      open_ctrl8=np.asarray(open_c8, dtype=np.float32),
  )
  print(f"Saved Yaw hand bank (16 home + 16 open settled 68-DOF poses) to {out_path}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--target-n", type=int, default=1024)
  parser.add_argument("--max-candidates", type=int, default=4000)
  parser.add_argument("--max-twist-deg", type=float, default=2.5)
  parser.add_argument("--u-init-rad", type=float, default=0.03)
  parser.add_argument("--seed", type=int, default=2026)
  parser.add_argument("--skip-yaw", action="store_true")
  parser.add_argument("--turn-u", action="store_true", help="Build only the TurnU bank")
  args = parser.parse_args()
  build_roll_bank(args.target_n, args.max_candidates, args.max_twist_deg, args.u_init_rad, args.seed,
                  turn_u=args.turn_u)
  if not args.skip_yaw and not args.turn_u:
    build_yaw_bank(args.seed + 1)


if __name__ == "__main__":
  main()
