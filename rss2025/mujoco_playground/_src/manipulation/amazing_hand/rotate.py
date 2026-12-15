"""Zero-camera GAN i4 Leap CubeHoldU -> CubeRotateU (index) & CubeRotateL (last)."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx

from mujoco_playground._src import mjx_env
from mujoco_playground._src.manipulation.amazing_hand import amazing_hand_constants as consts
from mujoco_playground._src.manipulation.amazing_hand import base as amazing_hand_base


def _quat_mul(a: jax.Array, b: jax.Array) -> jax.Array:
  w1, x1, y1, z1 = a[0], a[1], a[2], a[3]
  w2, x2, y2, z2 = b[0], b[1], b[2], b[3]
  return jp.array([
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
  ])


def _two_scale_prox(err_sq: jax.Array) -> jax.Array:
  """Wide attraction from 5+ cm away + tight lock within 1 cm."""
  return 0.45 * jp.exp(-200.0 * err_sq) + 0.55 * jp.exp(-1500.0 * err_sq)


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.05,
      sim_dt=0.01,
      action_scale=0.5,
      action_repeat=1,
      ema_alpha=1.0,
      episode_length=1000,
      history_len=3,
      success_threshold=0.22,
      hold_only=False,
      # Stage 1 defaults; raise in Stage 2 DR for full GAN i4 magnets & gyro drift
      detent_min=0.0018,
      detent_max=0.0035,
      gyro_update_steps=2,   # 20 Hz policy / 2 = 10 Hz GAN i4 BLE gyro
      gyro_drift_max=0.05,   # rad yaw drift (+/-3 deg in S1; raise to 0.18 in S2)
      obs_noise=config_dict.create(
          level=1.0,
          scales=config_dict.create(
              joint_pos=0.02,
              cube_ori=0.04,
          ),
      ),
      reward_config=config_dict.create(
          scales=config_dict.create(
              # Rotation terms (active when hold_only=False)
              hwm_progress=90.0,
              finger_progress=45.0,
              layer_success=150.0,
              # Two-phase grasp & antipodal center-face pinch terms
              acquire_assist=1.0,
              finger_reach=1.6,
              pinch_hold=2.8,
              index_poise=1.4,
              release_extra=-1.2,
              hold_still=-0.3,
              # Shared safety & smoothness
              base_pos=-14.0,
              base_angvel=-0.10,
              hand_pose=-0.002,
              action_rate=-0.03,
              torques=-0.02,
              squeeze=-20.0,
              termination=-30.0,
          ),
      ),
      impl="warp",
      naconmax=60 * 1024,
      njmax=300,
  )


class CubeRotate(amazing_hand_base.AmazingHandEnv):
  """Zero-camera grasp-and-turn env: all fingers position -> f4+f2 antipodal pinch -> f1/f3 turns."""

  def __init__(
      self,
      layer_mode: str = "U",
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    assert layer_mode in ("R", "L", "U"), f"Unsupported layer_mode: {layer_mode}"
    self._layer_mode = layer_mode
    xml_path = (consts.ROOT_PATH / "xmls" / f"scene_mjx_rubiks_{layer_mode}.xml").as_posix()
    super().__init__(
        xml_path=xml_path,
        config=config,
        config_overrides=config_overrides,
    )
    self._post_init()

  def _post_init(self) -> None:
    self._hand_qids = jp.array(
        [self._mj_model.jnt_qposadr[self._mj_model.joint(n).id] for n in consts.JOINT_NAMES]
    )
    self._hand_dqids = jp.array(
        [self._mj_model.jnt_dofadr[self._mj_model.joint(n).id] for n in consts.JOINT_NAMES]
    )
    cube_jid = self._mj_model.joint("cube_freejoint").id
    self._cube_qpos_adr = int(self._mj_model.jnt_qposadr[cube_jid])
    self._cube_dof_adr = int(self._mj_model.jnt_dofadr[cube_jid])

    hinge_jid = self._mj_model.joint("layer_hinge").id
    self._layer_qpos_adr = int(self._mj_model.jnt_qposadr[hinge_jid])
    self._layer_dof_adr = int(self._mj_model.jnt_dofadr[hinge_jid])

    self._init_q = jp.array(self._mj_model.keyframe("home").qpos)
    self._default_pose = self._init_q[self._hand_qids]
    self._lowers = jp.array(self._mj_model.actuator_ctrlrange[:, 0])
    self._uppers = jp.array(self._mj_model.actuator_ctrlrange[:, 1])

    self._palm_sid = self._mj_model.site("grasp_site").id
    self._cube_center_sid = self._mj_model.site("cube_center").id
    self._layer_center_sid = self._mj_model.site("layer_center").id
    self._tip_sids = jp.array(
        [self._mj_model.site(n).id for n in consts.FINGERTIP_NAMES]
    )
    if self._layer_mode in ("R", "U"):
      primary_name = "f1_tip"
      spare_name = "f3_tip"
    else:
      primary_name = "f3_tip"
      spare_name = "f1_tip"
    self._primary_tip_sid = self._mj_model.site(primary_name).id
    self._spare_tip_sid = self._mj_model.site(spare_name).id
    self._middle_tip_sid = self._mj_model.site("f2_tip").id
    self._thumb_tip_sid = self._mj_model.site("f4_tip").id

    pinch_u_file = Path.home() / "robotics/solved_pinch_U.json"
    if self._layer_mode == "U":
      if pinch_u_file.exists():
        solved = json.loads(pinch_u_file.read_text())
        self._pinch_ctrl = jp.array(solved["ctrl"])
        self._goal_cube_pos = jp.array(solved["cube_pos"])
      else:
        self._pinch_ctrl = jp.array([-0.005, -0.263, -0.109, -0.745, 0.0, 0.0, 0.363, -0.438])
        self._goal_cube_pos = jp.array([0.1166, -0.0064, 0.0616])
      # Antipodal -Y / +Y center-face pinch on stationary lower 2/3 base; f1 poised on +X of top U slice
      self._thumb_target_loc = jp.array([-0.0050, -0.0345, -0.0040])
      self._middle_target_loc = jp.array([ 0.0150,  0.0345, -0.0040])
      self._primary_target_loc = jp.array([ 0.0378, -0.0120,  0.0160])
      self._base_c_loc = jp.array([0.0, 0.0, -0.00933])
      self._base_h_loc = jp.array([0.028, 0.028, 0.01867])
    elif self._layer_mode == "R":
      self._pinch_ctrl = self._default_pose
      self._goal_cube_pos = jp.array([0.096, -0.006, 0.045])
      self._thumb_target_loc = jp.array([-0.0378,  0.0050, 0.0000])
      self._middle_target_loc = jp.array([ 0.0378,  0.0080, 0.0000])
      self._primary_target_loc = jp.array([ 0.0080, -0.0378, 0.0000])
      self._base_c_loc = jp.array([0.0, 0.00933, 0.0])
      self._base_h_loc = jp.array([0.028, 0.01867, 0.028])
    else:
      self._pinch_ctrl = self._default_pose
      self._goal_cube_pos = jp.array([0.096, 0.004, 0.045])
      self._thumb_target_loc = jp.array([-0.0378, -0.0080, 0.0000])
      self._middle_target_loc = jp.array([ 0.0378, -0.0050, 0.0000])
      self._primary_target_loc = jp.array([ 0.0080,  0.0378, 0.0000])
      self._base_c_loc = jp.array([0.0, -0.00933, 0.0])
      self._base_h_loc = jp.array([0.028, 0.01867, 0.028])

  def _finger_role_metrics(
      self, data: mjx.Data
  ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Measure antipodal center-face pinch (f4 & f2) and primary turning finger poise."""
    cube_pos = data.site_xpos[self._cube_center_sid]
    r_cube = jp.reshape(data.site_xmat[self._cube_center_sid], (3, 3))

    primary_loc = r_cube.T @ (data.site_xpos[self._primary_tip_sid] - cube_pos)
    spare_loc = r_cube.T @ (data.site_xpos[self._spare_tip_sid] - cube_pos)
    middle_loc = r_cube.T @ (data.site_xpos[self._middle_tip_sid] - cube_pos)
    thumb_loc = r_cube.T @ (data.site_xpos[self._thumb_tip_sid] - cube_pos)

    t_err_sq = jp.sum(jp.square(thumb_loc - self._thumb_target_loc))
    m_err_sq = jp.sum(jp.square(middle_loc - self._middle_target_loc))
    p_err_sq = jp.sum(jp.square(primary_loc - self._primary_target_loc))

    if self._layer_mode == "U":
      # Keep f4 & f2 below the +9.33 mm U-layer seam while pinching -Y and +Y face centers
      t_below_seam = jax.nn.sigmoid((0.009 - thumb_loc[2]) / 0.004)
      m_below_seam = jax.nn.sigmoid((0.009 - middle_loc[2]) / 0.004)
      p_above_seam = jax.nn.sigmoid((primary_loc[2] - 0.005) / 0.004)

      thumb_on_base = t_below_seam * _two_scale_prox(t_err_sq)
      middle_on_base = m_below_seam * _two_scale_prox(m_err_sq)
      base_pinch = jp.sqrt(thumb_on_base * middle_on_base + 1e-8)
      primary_on_layer = p_above_seam * _two_scale_prox(p_err_sq)

      s_cube_d = jp.linalg.norm(jp.maximum(jp.abs(spare_loc) - 0.028, 0.0))
      spare_on_cube = jp.exp(-60.0 * jp.maximum(s_cube_d - 0.014, 0.0))
      p_base_d = jp.linalg.norm(
          jp.maximum(jp.abs(primary_loc - self._base_c_loc) - self._base_h_loc, 0.0)
      )
      p_on_base = jax.nn.sigmoid((0.006 - primary_loc[2]) / 0.003) * jp.exp(
          -60.0 * jp.maximum(p_base_d - 0.013, 0.0)
      )
      extra_contact = spare_on_cube + 0.9 * p_on_base
    else:
      layer_sign = -1.0 if self._layer_mode == "R" else 1.0
      thumb_not_on_top = jax.nn.sigmoid((0.018 - thumb_loc[2]) / 0.004)
      thumb_on_base = thumb_not_on_top * _two_scale_prox(t_err_sq)
      middle_on_base = _two_scale_prox(m_err_sq)
      base_pinch = jp.sqrt(thumb_on_base * middle_on_base + 1e-8)

      p_past_seam = jax.nn.sigmoid((layer_sign * primary_loc[1] - 0.005) / 0.004)
      primary_on_layer = p_past_seam * _two_scale_prox(p_err_sq)

      s_cube_d = jp.linalg.norm(jp.maximum(jp.abs(spare_loc) - 0.028, 0.0))
      spare_on_cube = jp.exp(-60.0 * jp.maximum(s_cube_d - 0.014, 0.0))
      p_base_d = jp.linalg.norm(
          jp.maximum(jp.abs(primary_loc - self._base_c_loc) - self._base_h_loc, 0.0)
      )
      p_on_base = jax.nn.sigmoid((-layer_sign * primary_loc[1] + 0.006) / 0.003) * jp.exp(
          -60.0 * jp.maximum(p_base_d - 0.013, 0.0)
      )
      extra_contact = spare_on_cube + 0.9 * p_on_base

    return primary_on_layer, base_pinch, thumb_on_base, middle_on_base, extra_contact

  def reset(self, rng: jax.Array) -> mjx_env.State:
    (
        rng,
        rng_mode,
        rng_hand,
        rng_pos,
        rng_axis,
        rng_ang,
        rng_layer,
        rng_dir,
        rng_detent,
        rng_drift,
        rng_obs,
    ) = jax.random.split(rng, 11)

    # 60% near-pinch reference resets + 40% looser acquisition resets (all fingers help center)
    near_pinch = jax.random.uniform(rng_mode, ()) < 0.60
    base_hand = jp.where(near_pinch, self._pinch_ctrl, 0.5 * (self._pinch_ctrl + self._default_pose))
    hand_jitter = jp.where(near_pinch, 0.08, 0.16)
    hand_q = jp.clip(
        base_hand + jax.random.uniform(rng_hand, (consts.NU,), minval=-hand_jitter, maxval=hand_jitter),
        self._lowers,
        self._uppers,
    )

    qpos = self._init_q.at[self._hand_qids].set(hand_q)
    pos_scale = jp.where(
        near_pinch,
        jp.array([0.006, 0.006, 0.004]),
        jp.array([0.014, 0.014, 0.008]),
    )
    pos_jitter = jax.random.uniform(rng_pos, (3,), minval=-pos_scale, maxval=pos_scale)
    axis = jax.random.normal(rng_axis, (3,))
    axis = axis / (jp.linalg.norm(axis) + 1e-6)
    ang_lim = jp.where(near_pinch, 0.14, 0.28)
    ang = jax.random.uniform(rng_ang, (), minval=-ang_lim, maxval=ang_lim)
    cube_quat = jp.concatenate([jp.array([jp.cos(0.5 * ang)]), axis * jp.sin(0.5 * ang)])

    qpos = qpos.at[self._cube_qpos_adr : self._cube_qpos_adr + 3].set(self._goal_cube_pos + pos_jitter)
    qpos = qpos.at[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7].set(cube_quat)

    init_layer = jax.random.uniform(rng_layer, (), minval=-0.06, maxval=0.06)
    qpos = qpos.at[self._layer_qpos_adr].set(init_layer)

    qvel = jp.zeros(self.mjx_model.nv)
    data = mjx_env.make_data(
        self.mj_model,
        qpos=qpos,
        qvel=qvel,
        ctrl=hand_q,
        impl=self._config.impl,
        naconmax=self._config.naconmax,
        njmax=self._config.njmax,
    )

    detent_strength = jax.random.uniform(
        rng_detent, (), minval=self._config.detent_min, maxval=self._config.detent_max
    )
    yaw_drift = jax.random.uniform(
        rng_drift, (), minval=-self._config.gyro_drift_max, maxval=self._config.gyro_drift_max
    )
    gyro_drift_quat = jp.array([jp.cos(0.5 * yaw_drift), 0.0, 0.0, jp.sin(0.5 * yaw_drift)])
    init_gyro = _quat_mul(gyro_drift_quat, cube_quat)
    init_gyro = init_gyro / (jp.linalg.norm(init_gyro) + 1e-6)

    target_dir = jax.random.choice(rng_dir, jp.array([-1.0, 1.0]))
    target_angle = target_dir * (jp.pi / 2.0)
    angle_err = jp.abs(init_layer - target_angle)

    h_len = int(self._config.history_len)
    info = {
        "rng": rng,
        "step": jp.array(0, dtype=jp.int32),
        "turn_step": jp.array(0, dtype=jp.int32),
        "last_act": jp.zeros(self.mjx_model.nu),
        "motor_targets": hand_q,
        "qpos_hist": jp.tile(hand_q, h_len),
        "act_hist": jp.zeros(h_len * consts.NU),
        "gyro_quat": init_gyro,
        "gyro_drift_quat": gyro_drift_quat,
        "detent_strength": detent_strength,
        "target_dir": target_dir,
        "target_angle": target_angle,
        "min_angle_err": angle_err,
        "turn_primary_peak": jp.array(0.0),
        "turn_grip_peak": jp.array(0.0),
        "successes": jp.array(0.0),
    }

    obs = self._get_obs(data, info, rng_obs)
    metrics = {
        "reward/hwm_progress": jp.zeros(()),
        "reward/finger_progress": jp.zeros(()),
        "reward/layer_success": jp.zeros(()),
        "reward/acquire_assist": jp.zeros(()),
        "reward/finger_reach": jp.zeros(()),
        "reward/pinch_hold": jp.zeros(()),
        "reward/index_poise": jp.zeros(()),
        "reward/release_extra": jp.zeros(()),
        "reward/hold_still": jp.zeros(()),
        "reward/base_pos": jp.zeros(()),
        "reward/base_angvel": jp.zeros(()),
        "reward/hand_pose": jp.zeros(()),
        "reward/action_rate": jp.zeros(()),
        "reward/torques": jp.zeros(()),
        "reward/squeeze": jp.zeros(()),
        "reward/termination": jp.zeros(()),
        "reward/success": jp.zeros(()),
        "successes": jp.zeros(()),
    }
    return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    rng, rng_dir, rng_j, rng_q, rng_obs = jax.random.split(state.info["rng"], 5)

    delta = action * self._config.action_scale
    motor_targets = state.info["motor_targets"] + delta
    motor_targets = jp.clip(motor_targets, self._lowers, self._uppers)
    motor_targets = (
        self._config.ema_alpha * motor_targets
        + (1.0 - self._config.ema_alpha) * state.info["motor_targets"]
    )

    # 100 Hz GAN i4 Leap ball-core magnetic detent torque
    detent_k = state.info["detent_strength"]

    def substep(d, _):
      ang = d.qpos[self._layer_qpos_adr]
      tau = -detent_k * (0.75 * jp.sin(4.0 * ang) + 0.25 * jp.sin(8.0 * ang))
      d = d.replace(qfrc_applied=d.qfrc_applied.at[self._layer_dof_adr].set(tau))
      d = mjx_env.step(self.mjx_model, d, motor_targets, 1)
      return d, None

    data, _ = jax.lax.scan(substep, state.data, None, length=self.n_substeps)

    # Measurements
    layer_angle = data.qpos[self._layer_qpos_adr]
    layer_vel = data.qvel[self._layer_dof_adr]
    cube_pos = data.site_xpos[self._cube_center_sid]
    palm_pos = data.site_xpos[self._palm_sid]
    r_cube = jp.reshape(data.site_xmat[self._cube_center_sid], (3, 3))
    cube_angvel = data.qvel[self._cube_dof_adr + 3 : self._cube_dof_adr + 6]
    hand_qpos = data.qpos[self._hand_qids]

    target_angle = state.info["target_angle"]
    angle_err = jp.abs(layer_angle - target_angle)

    hwm_prog = jp.maximum(state.info["min_angle_err"] - angle_err, 0.0)
    new_min_err = jp.minimum(state.info["min_angle_err"], angle_err)

    palm_dist = jp.linalg.norm(cube_pos - palm_pos)
    dropped = (cube_pos[2] < -0.04) | (palm_dist > 0.13)
    done = dropped.astype(jp.float32)

    primary_on_layer, base_pinch, thumb_on_base, middle_on_base, extra_contact = self._finger_role_metrics(data)
    pos_err_sq = jp.sum(jp.square(cube_pos - self._goal_cube_pos))
    ori_err = jp.clip((3.0 - jp.trace(r_cube)) * 0.5, 0.0, 2.0)
    in_pose = jp.exp(-320.0 * pos_err_sq) * jp.exp(-2.5 * ori_err)

    hold_mode = float(self._config.hold_only)
    turn_mode = 1.0 - hold_mode
    g_weight = 0.85 * hold_mode + 0.18 * turn_mode

    active_drive = primary_on_layer * jp.clip(hwm_prog * 15.0, 0.0, 1.0)
    turn_peak = jp.maximum(state.info["turn_primary_peak"], active_drive)
    grip_peak = jp.maximum(state.info["turn_grip_peak"], base_pinch * primary_on_layer)

    reached = (
        (angle_err < self._config.success_threshold)
        & (jp.abs(layer_vel) < 6.0)
        & (~dropped)
        & (turn_mode > 0.5)
    )
    clean_reached = reached & (turn_peak > 0.30)
    success_weight = jp.clip(0.35 + 0.65 * grip_peak, 0.25, 1.0)

    excess_force = jp.sum(jp.square(jp.maximum(jp.abs(data.actuator_force) - 0.15, 0.0)))

    scales = self._config.reward_config.scales
    r_terms = {
        "hwm_progress": turn_mode * hwm_prog,
        "finger_progress": turn_mode * hwm_prog * primary_on_layer * (0.4 + 0.6 * base_pinch),
        "layer_success": turn_mode * reached.astype(jp.float32) * success_weight,
        "acquire_assist": g_weight * in_pose,
        "finger_reach": g_weight * (0.45 * thumb_on_base + 0.45 * middle_on_base + 0.30 * primary_on_layer),
        "pinch_hold": g_weight * in_pose * base_pinch,
        "index_poise": g_weight * in_pose * base_pinch * primary_on_layer,
        "release_extra": g_weight * in_pose * extra_contact,
        "hold_still": hold_mode * jp.abs(layer_angle),
        "base_pos": pos_err_sq,
        "base_angvel": jp.sum(jp.square(cube_angvel)),
        "hand_pose": jp.sum(jp.square(hand_qpos - self._pinch_ctrl)),
        "action_rate": jp.sum(jp.square(action - state.info["last_act"])),
        "torques": jp.sum(jp.square(data.actuator_force)),
        "squeeze": excess_force,
        "termination": done,
    }
    scaled = {k: v * scales[k] for k, v in r_terms.items()}
    reward = jp.clip(sum(scaled.values()), -100.0, 1000.0)

    lvl = self._config.obs_noise.level
    sc = self._config.obs_noise.scales
    noisy_qpos = hand_qpos + lvl * sc.joint_pos * jax.random.uniform(
        rng_j, (consts.NU,), minval=-1.0, maxval=1.0
    )
    qpos_hist = jp.concatenate([noisy_qpos, state.info["qpos_hist"][:-consts.NU]])
    act_hist = jp.concatenate([action, state.info["act_hist"][:-consts.NU]])

    next_step = state.info["step"] + 1
    true_quat = data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7]
    drifted_quat = _quat_mul(state.info["gyro_drift_quat"], true_quat)
    noisy_quat = drifted_quat + lvl * sc.cube_ori * jax.random.uniform(
        rng_q, (4,), minval=-1.0, maxval=1.0
    )
    noisy_quat = noisy_quat / (jp.linalg.norm(noisy_quat) + 1e-6)
    gyro_refresh = (next_step % int(self._config.gyro_update_steps)) == 0
    new_gyro_quat = jp.where(gyro_refresh, noisy_quat, state.info["gyro_quat"])

    next_dir = jax.random.choice(rng_dir, jp.array([-1.0, 1.0]))
    new_target_dir = jp.where(reached, next_dir, state.info["target_dir"])
    new_target_angle = jp.where(
        reached,
        target_angle + next_dir * (jp.pi / 2.0),
        target_angle,
    )
    new_min_err = jp.where(reached, jp.abs(layer_angle - new_target_angle), new_min_err)
    new_turn_step = jp.where(reached, jp.array(0, dtype=jp.int32), state.info["turn_step"] + 1)
    new_turn_peak = jp.where(reached, jp.array(0.0), turn_peak)
    new_grip_peak = jp.where(reached, jp.array(0.0), grip_peak)
    hold_step_ok = (
        (hold_mode > 0.5)
        & (base_pinch > 0.45)
        & (in_pose > 0.45)
        & (extra_contact < 0.40)
        & (~dropped)
    )
    new_successes = state.info["successes"] + jp.where(
        hold_mode > 0.5,
        hold_step_ok.astype(jp.float32) * 0.01,
        clean_reached.astype(jp.float32),
    )

    new_info = {
        **state.info,
        "rng": rng,
        "step": next_step,
        "turn_step": new_turn_step,
        "last_act": action,
        "motor_targets": motor_targets,
        "qpos_hist": qpos_hist,
        "act_hist": act_hist,
        "gyro_quat": new_gyro_quat,
        "target_dir": new_target_dir,
        "target_angle": new_target_angle,
        "min_angle_err": new_min_err,
        "turn_primary_peak": new_turn_peak,
        "turn_grip_peak": new_grip_peak,
        "successes": new_successes,
    }

    obs = self._get_obs(data, new_info, rng_obs)
    metrics = dict(state.metrics)
    for k, v in scaled.items():
      metrics[f"reward/{k}"] = v
    metrics["reward/success"] = jp.where(
        hold_mode > 0.5, hold_step_ok.astype(jp.float32), clean_reached.astype(jp.float32)
    )
    metrics["successes"] = new_successes

    return state.replace(
        data=data, obs=obs, reward=reward, done=done, metrics=metrics, info=new_info
    )

  def _get_obs(
      self, data: mjx.Data, info: Dict[str, Any], rng: jax.Array
  ) -> Dict[str, jax.Array]:
    del rng
    # Actor (54 dims): 100% GAN i4 Leap + SCS0009 (zero camera, zero continuous face angle)
    turn_time_norm = jp.clip(info["turn_step"].astype(jp.float32) / 40.0, 0.0, 1.0)
    cmd_dir = jp.where(float(self._config.hold_only) > 0.5, 0.0, info["target_dir"])
    state_obs = jp.concatenate([
        info["qpos_hist"],
        info["act_hist"],
        info["gyro_quat"],
        jp.array([cmd_dir, turn_time_norm]),
    ])

    # Critic (104 dims): full ground-truth physics for asymmetric PPO
    hand_qvel = data.qvel[self._hand_dqids]
    cube_pos = data.site_xpos[self._cube_center_sid]
    palm_pos = data.site_xpos[self._palm_sid]
    layer_pos = data.site_xpos[self._layer_center_sid]
    cube_rel_pos = cube_pos - palm_pos
    cube_quat = data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7]
    cube_linvel = data.qvel[self._cube_dof_adr : self._cube_dof_adr + 3]
    cube_angvel = data.qvel[self._cube_dof_adr + 3 : self._cube_dof_adr + 6]
    layer_angle = data.qpos[self._layer_qpos_adr]
    layer_vel = data.qvel[self._layer_dof_adr]
    signed_err = jp.clip(info["target_angle"] - layer_angle, -jp.pi, jp.pi)
    tips_rel_layer = (data.site_xpos[self._tip_sids] - layer_pos).ravel()
    primary_on_layer, base_pinch, thumb_on_base, middle_on_base, _ = self._finger_role_metrics(data)

    priv_obs = jp.concatenate([
        state_obs,
        cube_rel_pos,
        cube_quat,
        hand_qvel,
        cube_linvel,
        cube_angvel,
        jp.array([
            jp.sin(layer_angle),
            jp.cos(layer_angle),
            signed_err,
            layer_vel,
            info["detent_strength"] * 100.0,
            primary_on_layer,
            base_pinch,
            thumb_on_base,
            middle_on_base,
        ]),
        tips_rel_layer,
        data.actuator_force,
    ])
    return {"state": state_obs, "privileged_state": priv_obs}


def hold_u_config() -> config_dict.ConfigDict:
  cfg = default_config()
  cfg.hold_only = True
  return cfg


def hold_r_config() -> config_dict.ConfigDict:
  cfg = default_config()
  cfg.hold_only = True
  return cfg


class CubeHoldU(CubeRotate):
  """Stage A: All fingers assist -> hand off to f4+f2 -Y/+Y center-face pinch with f1 poised on U."""

  def __init__(
      self,
      config: config_dict.ConfigDict = hold_u_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    super().__init__(layer_mode="U", config=config, config_overrides=config_overrides)


class CubeRotateU(CubeRotate):
  """Stage B: Top layer (U / U') rotation with index finger while thumb+middle pinch -Y/+Y faces."""

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    super().__init__(layer_mode="U", config=config, config_overrides=config_overrides)


class CubeHoldR(CubeRotate):
  """Legacy R-layer hold class kept for registry compatibility."""

  def __init__(
      self,
      config: config_dict.ConfigDict = hold_r_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    super().__init__(layer_mode="R", config=config, config_overrides=config_overrides)


class CubeRotateR(CubeRotate):
  """Legacy R-layer rotation class kept for registry compatibility."""

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    super().__init__(layer_mode="R", config=config, config_overrides=config_overrides)


class CubeRotateL(CubeRotate):
  """Left layer (L / L') rotation with last finger while thumb+middle pinch base."""

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    super().__init__(layer_mode="L", config=config, config_overrides=config_overrides)


def domain_randomize(model: mjx.Model, rng: jax.Array):
  """Randomize fingertip/cube friction, cube mass, speedcube tension, and servo gains."""
  mj_model = CubeRotateU().mj_model
  cube_bid = mj_model.body("cube").id
  layer_bid = mj_model.body("cube_layer").id
  cube_gid = mj_model.geom("cube").id
  layer_gid = mj_model.geom("cube_layer_geom").id
  hinge_dof = int(mj_model.jnt_dofadr[mj_model.joint("layer_hinge").id])

  @jax.vmap
  def rand(rng):
    k1, k2, k3, k4 = jax.random.split(rng, 4)
    fric_scale = jax.random.uniform(k1, (), minval=0.65, maxval=1.35)
    geom_friction = model.geom_friction.at[cube_gid, 0].multiply(fric_scale)
    geom_friction = geom_friction.at[layer_gid, 0].multiply(fric_scale)

    mass_scale = jax.random.uniform(k2, (), minval=0.80, maxval=1.20)
    body_mass = model.body_mass.at[cube_bid].multiply(mass_scale)
    body_mass = body_mass.at[layer_bid].multiply(mass_scale)

    damping_val = jax.random.uniform(k3, (), minval=0.0004, maxval=0.0018)
    dof_damping = model.dof_damping.at[hinge_dof].set(damping_val)

    kp_scale = jax.random.uniform(k4, (consts.NU,), minval=0.85, maxval=1.15)
    actuator_gainprm = model.actuator_gainprm.at[:, 0].multiply(kp_scale)
    actuator_biasprm = model.actuator_biasprm.at[:, 1].multiply(kp_scale)
    return geom_friction, body_mass, dof_damping, actuator_gainprm, actuator_biasprm

  geom_friction, body_mass, dof_damping, gainprm, biasprm = rand(rng)
  in_axes = jax.tree_util.tree_map(lambda x: None, model)
  in_axes = in_axes.tree_replace({
      "geom_friction": 0,
      "body_mass": 0,
      "dof_damping": 0,
      "actuator_gainprm": 0,
      "actuator_biasprm": 0,
  })
  model = model.tree_replace({
      "geom_friction": geom_friction,
      "body_mass": body_mass,
      "dof_damping": dof_damping,
      "actuator_gainprm": gainprm,
      "actuator_biasprm": biasprm,
  })
  return model, in_axes
