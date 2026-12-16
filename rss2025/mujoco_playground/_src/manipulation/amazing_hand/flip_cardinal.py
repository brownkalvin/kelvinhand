"""Zero-camera single-axis 90-deg whole-cube flip primitives (FlipYaw, FlipPitch, FlipRoll, FlipRollPos)."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math
import numpy as np

from mujoco_playground._src import mjx_env
from mujoco_playground._src.manipulation.amazing_hand import amazing_hand_constants as consts
from mujoco_playground._src.manipulation.amazing_hand import base as amazing_hand_base
from mujoco_playground._src.manipulation.amazing_hand import hardware


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.05,
      sim_dt=0.005,
      action_scale=0.45,
      action_repeat=1,
      ema_alpha=0.85,
      episode_length=400,          # 20 s per episode
      snap_tol_rad=0.38,           # ~16.0 deg alignment window
      settle_vel_rad=2.2,          # max ||cube_angvel|| to count as settled
      settle_steps_req=2,          # 0.15 s crisp hold before chaining next 90 deg flip
      wrist_x_min=0.068,           # only penalize sliding backward into wrist dead zone
      history_len=3,
      obs_noise=config_dict.create(
          level=1.0,
          scales=config_dict.create(
              joint_pos=0.02,
              cube_ori=0.03,
          ),
      ),
      reward_config=config_dict.create(
          scales=config_dict.create(
              hwm_progress=60.0,   # high-water-mark progress toward +90 deg (kills wiggle)
              settle_hold=4.0,     # pays while holding still inside alignment window
              completion=120.0,    # sparse bonus after crisp settle
              wrist_guard=-5.0,
              ori_cost=0.0,
              thumb_cue=0.0,    # only penalizes cube drifting backward past x < 0.068 m
              action_rate=-0.02,
              torques=-0.01,
              termination=-30.0,
          ),
      ),
      impl="warp",
      naconmax=60 * 1024,
      njmax=260,
  )


def _quat_angle_err(q1: jax.Array, q2: jax.Array) -> jax.Array:
  qd = math.normalize(math.quat_mul(q1, math.quat_inv(q2)))
  return 2.0 * jp.arcsin(jp.clip(math.norm(qd[1:]), 0.0, 1.0))


def _axis_angle_quat(axis: jax.Array, angle_rad: jax.Array) -> jax.Array:
  half = 0.5 * angle_rad
  return jp.concatenate([jp.array([jp.cos(half)]), axis * jp.sin(half)])


class _CubeFlipCardinal(amazing_hand_base.AmazingHandEnv):
  """Rotate a 56 mm Rubik's Cube by repeated +90 deg steps around one cardinal world axis."""

  AXIS: Tuple[float, float, float] = (0.0, 0.0, 1.0)
  XML_NAME: str = "scene_mjx_rubiks_solid.xml"

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    xml_path = (consts.ROOT_PATH / "xmls" / self.XML_NAME).as_posix()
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
    self._cube_bid = self._mj_model.body("cube").id

    self._init_q = jp.array(self._mj_model.keyframe("home").qpos)
    self._default_pose = self._init_q[self._hand_qids]
    self._base_cube_pos = self._init_q[self._cube_qpos_adr : self._cube_qpos_adr + 3]
    self._lowers = jp.array(self._mj_model.actuator_ctrlrange[:, 0])
    self._uppers = jp.array(self._mj_model.actuator_ctrlrange[:, 1])

    self._palm_sid = self._mj_model.site("grasp_site").id
    self._cube_center_sid = self._mj_model.site("cube_center").id
    self._tip_sids = jp.array(
        [self._mj_model.site(n).id for n in consts.FINGERTIP_NAMES]
    )

    axis = jp.array(self.AXIS, dtype=jp.float32)
    axis = axis / jp.linalg.norm(axis)
    self._axis = axis
    self._q_delta_90 = math.normalize(_axis_angle_quat(axis, jp.array(jp.pi / 2.0)))

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, rng_hand, rng_pos, rng_ax, rng_ang, rng_obs = jax.random.split(rng, 6)

    curl = float(self._config.get("reset_curl_range", 0.10))
    hand_q = jp.clip(
        self._default_pose + jax.random.uniform(rng_hand, (consts.NU,), minval=-curl, maxval=curl),
        self._lowers,
        self._uppers,
    )
    qpos = self._init_q.at[self._hand_qids].set(hand_q)

    pos_jitter = jax.random.uniform(
        rng_pos, (3,), minval=jp.array([-0.006, -0.006, -0.003]), maxval=jp.array([0.006, 0.006, 0.005])
    )
    cube_pos = self._base_cube_pos + pos_jitter
    if "reset_pos_min" in self._config:
      cube_pos = jax.random.uniform(
          rng_pos, (3,), minval=jp.array(self._config.reset_pos_min),
          maxval=jp.array(self._config.reset_pos_max),
      )
    rear_frac = float(self._config.get("rear_reset_frac", 0.0))
    if rear_frac > 0.0:
      rear_pos = jax.random.uniform(
          jax.random.fold_in(rng_pos, 1),
          (3,),
          minval=jp.array(self._config.rear_pos_min),
          maxval=jp.array(self._config.rear_pos_max),
      )
      use_rear = jax.random.uniform(jax.random.fold_in(rng_pos, 2), ()) < rear_frac
      cube_pos = jp.where(use_rear, rear_pos, cube_pos)
    qpos = qpos.at[self._cube_qpos_adr : self._cube_qpos_adr + 3].set(cube_pos)

    rand_ax = jax.random.normal(rng_ax, (3,))
    rand_ax = rand_ax / (jp.linalg.norm(rand_ax) + 1e-8)
    rand_ang = jax.random.uniform(rng_ang, (), minval=-0.12, maxval=0.12)
    q_init = math.normalize(_axis_angle_quat(rand_ax, rand_ang))
    qpos = qpos.at[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7].set(q_init)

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

    goal_quat = self._q_delta_90
    init_err = _quat_angle_err(q_init, goal_quat)
    init_prog = jp.clip((1.5707963 - init_err) / 1.5707963, 0.0, 1.0)

    h_len = int(self._config.history_len)
    info = {
        "rng": rng,
        "step": jp.array(0, dtype=jp.int32),
        "goal_quat": goal_quat,
        "gyro_quat": q_init,
        "max_prog": init_prog,
        "settle_steps": jp.array(0, dtype=jp.int32),
        "last_act": jp.zeros(self.mjx_model.nu),
        "motor_targets": hand_q,
        "qpos_hist": jp.tile(hand_q, h_len),
        "act_hist": jp.zeros(h_len * consts.NU),
        "successes": jp.array(0.0),
    }

    obs = self._get_obs(data, info, rng_obs)
    metrics = {
        "reward/hwm_progress": jp.zeros(()),
        "reward/settle_hold": jp.zeros(()),
        "reward/completion": jp.zeros(()),
        "reward/wrist_guard": jp.zeros(()),
        "reward/action_rate": jp.zeros(()),
        "reward/torques": jp.zeros(()),
        "reward/termination": jp.zeros(()),
        "reward/success": jp.zeros(()),
        "ori_err_deg": init_err * (180.0 / 3.14159265),
        "successes": jp.zeros(()),
    }
    return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    rng, rng_j, rng_q, rng_obs = jax.random.split(state.info["rng"], 4)
    step_num = state.info["step"] + 1

    delta = action * self._config.action_scale
    motor_targets = jp.clip(state.info["motor_targets"] + delta, self._lowers, self._uppers)
    motor_targets = (
        self._config.ema_alpha * motor_targets
        + (1.0 - self._config.ema_alpha) * state.info["motor_targets"]
    )

    data = mjx_env.step(self.mjx_model, state.data, motor_targets, self.n_substeps)

    cube_pos = data.site_xpos[self._cube_center_sid]
    palm_pos = data.site_xpos[self._palm_sid]
    cube_quat = math.normalize(data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7])
    cube_angvel = data.qvel[self._cube_dof_adr + 3 : self._cube_dof_adr + 6]
    hand_qpos = data.qpos[self._hand_qids]

    wrist_slip = jp.maximum(float(self._config.wrist_x_min) - cube_pos[0], 0.0)

    goal_quat = state.info["goal_quat"]
    ori_err = _quat_angle_err(cube_quat, goal_quat)
    prog = jp.clip((1.5707963 - ori_err) / 1.5707963, 0.0, 1.0)
    prev_max = state.info["max_prog"]
    new_max = jp.maximum(prev_max, prog)
    hwm_delta = jp.maximum(new_max - prev_max, 0.0)

    in_window = ori_err <= self._config.snap_tol_rad
    is_slow = jp.linalg.norm(cube_angvel) <= self._config.settle_vel_rad
    settling = in_window & is_slow
    settle_steps = jp.where(settling, state.info["settle_steps"] + 1, jp.array(0, dtype=jp.int32))
    completed = settle_steps >= int(self._config.settle_steps_req)

    cand_next_goal = math.normalize(math.quat_mul(self._q_delta_90, goal_quat))
    next_goal = jp.where(completed, cand_next_goal, goal_quat)
    next_err_after = _quat_angle_err(cube_quat, cand_next_goal)
    next_init_prog = jp.clip((1.5707963 - next_err_after) / 1.5707963, 0.0, 1.0)
    next_max_prog = jp.where(completed, next_init_prog, new_max)
    next_settle = jp.where(completed, jp.array(0, dtype=jp.int32), settle_steps)

    palm_dist = jp.linalg.norm(cube_pos - palm_pos)
    dropped = (cube_pos[2] < -0.02) | (palm_dist > 0.15) | jp.any(jp.isnan(data.qpos))
    done = dropped.astype(jp.float32)

    scales = self._config.reward_config.scales
    r_terms = {
        "hwm_progress": hwm_delta,
        "settle_hold": settling.astype(jp.float32),
        "completion": completed.astype(jp.float32),
        "wrist_guard": wrist_slip,
        "action_rate": jp.sum(jp.square(action - state.info["last_act"])),
        "torques": jp.sum(jp.square(data.actuator_force)),
        "termination": done,
    }
    scaled = {k: v * scales[k] for k, v in r_terms.items()}
    reward = jp.clip(sum(scaled.values()), -50.0, 150.0)

    lvl = self._config.obs_noise.level
    sc = self._config.obs_noise.scales
    q_noise = lvl * sc.cube_ori * jax.random.normal(rng_q, (4,))
    noisy_quat = math.normalize(cube_quat + q_noise)
    gyro_quat = jp.where((step_num % 2) == 0, noisy_quat, state.info["gyro_quat"])

    noisy_qpos = hand_qpos + lvl * sc.joint_pos * jax.random.uniform(
        rng_j, (consts.NU,), minval=-1.0, maxval=1.0
    )
    qpos_hist = jp.concatenate([noisy_qpos, state.info["qpos_hist"][:-consts.NU]])
    act_hist = jp.concatenate([action, state.info["act_hist"][:-consts.NU]])

    new_successes = state.info["successes"] + completed.astype(jp.float32)
    new_info = {
        **state.info,
        "rng": rng,
        "step": step_num,
        "goal_quat": next_goal,
        "gyro_quat": gyro_quat,
        "max_prog": next_max_prog,
        "settle_steps": next_settle,
        "last_act": action,
        "motor_targets": motor_targets,
        "qpos_hist": qpos_hist,
        "act_hist": act_hist,
        "successes": new_successes,
    }

    obs = self._get_obs(data, new_info, rng_obs)
    metrics = dict(state.metrics)
    for k, v in scaled.items():
      metrics[f"reward/{k}"] = v
    metrics["reward/success"] = completed.astype(jp.float32)
    metrics["ori_err_deg"] = ori_err * (180.0 / 3.14159265)
    metrics["successes"] = new_successes

    return state.replace(
        data=data, obs=obs, reward=reward, done=done, metrics=metrics, info=new_info
    )

  def _get_obs(
      self, data: mjx.Data, info: Dict[str, Any], rng: jax.Array
  ) -> Dict[str, jax.Array]:
    del rng
    q_diff = math.normalize(math.quat_mul(info["gyro_quat"], math.quat_inv(info["goal_quat"])))
    xmat_diff = math.quat_to_mat(q_diff).ravel()[3:]
    state_obs = jp.concatenate([info["qpos_hist"], info["act_hist"], xmat_diff])

    hand_qvel = data.qvel[self._hand_dqids]
    cube_pos = data.site_xpos[self._cube_center_sid]
    palm_pos = data.site_xpos[self._palm_sid]
    cube_rel_pos = cube_pos - palm_pos
    true_quat = math.normalize(data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7])
    true_q_diff = math.normalize(math.quat_mul(true_quat, math.quat_inv(info["goal_quat"])))
    true_xmat_diff = math.quat_to_mat(true_q_diff).ravel()[3:]
    ori_err = _quat_angle_err(true_quat, info["goal_quat"])
    cube_linvel = data.qvel[self._cube_dof_adr : self._cube_dof_adr + 3]
    cube_angvel = data.qvel[self._cube_dof_adr + 3 : self._cube_dof_adr + 6]
    tips_rel_cube = (data.site_xpos[self._tip_sids] - cube_pos).ravel()

    priv_obs = jp.concatenate([
        state_obs,
        cube_rel_pos,
        true_xmat_diff,
        jp.array([ori_err, info["max_prog"], info["settle_steps"].astype(jp.float32)]),
        hand_qvel,
        cube_linvel,
        cube_angvel,
        tips_rel_cube,
        data.actuator_force,
    ])
    return {"state": state_obs, "privileged_state": priv_obs}


class CubeFlipYaw(_CubeFlipCardinal):
  """Spin the whole cube +90 deg around +Z (flat on the palm)."""
  AXIS = (0.0, 0.0, 1.0)


class CubeFlipPitch(_CubeFlipCardinal):
  """Tumble the whole cube +90 deg around -Y."""
  AXIS = (0.0, -1.0, 0.0)


class CubeFlipRoll(_CubeFlipCardinal):
  """Roll the whole cube +90 deg around -X."""
  AXIS = (-1.0, 0.0, 0.0)


class CubeFlipRollPos(_CubeFlipCardinal):
  """Roll the whole cube +90 deg around +X (thumb pulls -Y edge down, f2/f3 roll +Y over)."""
  AXIS = (1.0, 0.0, 0.0)


def domain_randomize(model: mjx.Model, rng: jax.Array):
  mj_model = CubeFlipYaw().mj_model
  cube_bid = mj_model.body("cube").id
  cube_gid = mj_model.geom("cube").id

  @jax.vmap
  def rand(rng):
    k1, k2, k3 = jax.random.split(rng, 3)
    body_mass = model.body_mass.at[cube_bid].multiply(
        jax.random.uniform(k1, (), minval=0.80, maxval=1.20)
    )
    geom_friction = model.geom_friction.at[cube_gid, 0].multiply(
        jax.random.uniform(k2, (), minval=0.75, maxval=1.25)
    )
    kp_scale = jax.random.uniform(k3, (consts.NU,), minval=0.85, maxval=1.15)
    actuator_gainprm = model.actuator_gainprm.at[:, 0].multiply(kp_scale)
    actuator_biasprm = model.actuator_biasprm.at[:, 1].multiply(kp_scale)
    return body_mass, geom_friction, actuator_gainprm, actuator_biasprm

  body_mass, geom_friction, gainprm, biasprm = rand(rng)
  in_axes = jax.tree_util.tree_map(lambda x: None, model)
  in_axes = in_axes.tree_replace({
      "body_mass": 0,
      "geom_friction": 0,
      "actuator_gainprm": 0,
      "actuator_biasprm": 0,
  })
  model = model.tree_replace({
      "body_mass": body_mass,
      "geom_friction": geom_friction,
      "actuator_gainprm": gainprm,
      "actuator_biasprm": biasprm,
  })
  return model, in_axes


def real_config() -> config_dict.ConfigDict:
  cfg = default_config()
  cfg.snap_tol_rad = 0.28        # ~16.0 deg: drives cleanly inside 20 deg solver gate
  cfg.detent_min = 0.004
  cfg.detent_max = 0.010
  cfg.max_twist_rad = 0.26       # ~15 deg: terminate if top layer breaks detent
  cfg.settle_twist_rad = 0.12    # ~7 deg: must be aligned to count as settled
  cfg.reward_config.scales.slice_twist = -15.0
  return cfg


def phase4_yaw_config() -> config_dict.ConfigDict:
  cfg = real_config()
  cfg.phase4 = True
  cfg.wrist_x_min = 0.084
  cfg.reset_pos_min = [0.066, -0.015, 0.0295]
  cfg.reset_pos_max = [0.098, 0.015, 0.050]
  cfg.reset_curl_range = 0.20
  cfg.capture_single_yaw = False
  cfg.detent_min, cfg.detent_max = hardware.DETENT_NM
  cfg.settle_twist_rad = 0.21
  cfg.max_twist_rad = 0.785398163
  cfg.reward_config.scales.wrist_guard = -40.0
  cfg.reward_config.scales.forward = 15.0
  cfg.reward_config.scales.wrist_progress = 0.0
  cfg.reward_config.scales.goal_alignment = 0.0
  cfg.reward_config.scales.completion = 100.0
  cfg.max_action_delay = 2
  cfg.completion_min_x = 0.082
  cfg.forward_x_max = 0.0
  cfg.rear_reset_frac = 0.0
  cfg.rear_home_reset_frac = 0.0
  cfg.rear_pos_min = [0.066, -0.015, 0.0295]
  cfg.rear_pos_max = [0.078, 0.015, 0.050]
  cfg.hand_bank = "yaw_hand_bank.npz"
  cfg.dead_wrist_x = 0.056
  return cfg


class CubeFlipYawReal(_CubeFlipCardinal):
  """Spin the whole cube +90 deg around +Z on an unlocked magnetic GAN i4 Leap without twisting U."""

  AXIS = (0.0, 0.0, 1.0)
  XML_NAME = "scene_mjx_rubiks_U.xml"

  def __init__(
      self,
      config: config_dict.ConfigDict = phase4_yaw_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    super().__init__(config=config, config_overrides=config_overrides)
    self._hand_bank = None
    if self._config.get("phase4", False):
      hardware.configure_nominal(self._mj_model)
      self._mjx_model = mjx_env.put_model(self._mj_model, impl=self._config.impl)
      bank_name = self._config.get("hand_bank", "")
      if bank_name:
        bank = np.load(Path(__file__).parent / bank_name)
        self._hand_bank = (
            jp.asarray(bank["home_qpos68"], dtype=jp.float32),
            jp.asarray(bank["home_ctrl8"], dtype=jp.float32),
            jp.asarray(bank["open_qpos68"], dtype=jp.float32),
            jp.asarray(bank["open_ctrl8"], dtype=jp.float32),
        )

  def _post_init(self) -> None:
    super()._post_init()
    hinge_jid = self._mj_model.joint("layer_hinge").id
    self._layer_qpos_adr = int(self._mj_model.jnt_qposadr[hinge_jid])
    self._layer_dof_adr = int(self._mj_model.jnt_dofadr[hinge_jid])
    self._f4_tip_sid = self._mj_model.site("f4_tip").id

  def reset(self, rng: jax.Array) -> mjx_env.State:
    if self._config.get("phase4", False):
      rng, rng_det, hardware_rng, encoder_rng = jax.random.split(rng, 4)
    else:
      rng, rng_det = jax.random.split(rng)
    state = super().reset(rng)
    k_detent = jax.random.uniform(
        rng_det, (), minval=float(self._config.detent_min), maxval=float(self._config.detent_max)
    )
    info = {**state.info, "k_detent": k_detent}
    metrics = {
        **state.metrics,
        "reward/slice_twist": jp.zeros(()),
        "reward/ori_cost": jp.zeros(()),
        "reward/thumb_cue": jp.zeros(()),
        "layer_twist_deg": jp.zeros(()),
    }
    data = state.data
    if self._config.get("phase4", False):
      if self._hand_bank is not None:
        hardware_rng, pose_rng = jax.random.split(hardware_rng)
        home_q68, home_c8, open_q68, open_c8 = self._hand_bank
        p_idx = jax.random.randint(pose_rng, (), 0, home_q68.shape[0])
        cube_pos = data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 3]
        use_open = (cube_pos[2] < 0.046) | (cube_pos[0] < 0.084)
        rear_home_frac = float(self._config.get("rear_home_reset_frac", 0.0))
        if rear_home_frac > 0.0:
          rear_home = (cube_pos[0] < 0.082) & (
              jax.random.uniform(jax.random.fold_in(pose_rng, 1), ()) < rear_home_frac
          )
          use_open &= ~rear_home
        q68 = jp.where(use_open, open_q68[p_idx], home_q68[p_idx])
        c8 = jp.where(use_open, open_c8[p_idx], home_c8[p_idx])
        data = mjx_env.make_data(
            self.mj_model,
            qpos=data.qpos.at[:68].set(q68),
            qvel=data.qvel,
            ctrl=c8,
            impl=self._config.impl,
            naconmax=self._config.naconmax,
            njmax=self._config.njmax,
        )
        info["motor_targets"] = c8
      info.update(
          hardware.reset_info(
              hardware_rng,
              data.ctrl,
              info["gyro_quat"],
              max_delay=int(self._config.get("max_action_delay", 2)),
          )
      )
      info["rear_start"] = data.qpos[self._cube_qpos_adr] < self._config.wrist_x_min
      info["qpos_hist"] = jp.tile(
          hardware.noisy_joints(encoder_rng, data.qpos[self._hand_qids]),
          self._config.history_len,
      )
      metrics.update({"reward/forward": jp.zeros(()), "reward/wrist_progress": jp.zeros(()),
                      "reward/goal_alignment": jp.zeros(()),
                      "dropped": jp.zeros(()),
                      "layer_slip": jp.zeros(())})
    return state.replace(data=data, info=info, metrics=metrics, obs=self._get_obs(data, info, rng))

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    rng, rng_j, rng_q, rng_obs = jax.random.split(state.info["rng"], 4)
    step_num = state.info["step"] + 1

    delta = action * self._config.action_scale
    motor_targets = jp.clip(state.info["motor_targets"] + delta, self._lowers, self._uppers)
    motor_targets = (
        self._config.ema_alpha * motor_targets
        + (1.0 - self._config.ema_alpha) * state.info["motor_targets"]
    )

    phase4 = self._config.get("phase4", False)
    capture_single = self._config.get("capture_single_yaw", False)
    if phase4:
      servo_target, target_buffer = hardware.dequeue(
          state.info, motor_targets, state.data.ctrl, self.dt
      )
    else:
      servo_target = motor_targets

    # Apply GAN i4 Leap magnetic detent torque at every 5 ms physics substep
    k_detent = state.info["k_detent"]
    def _substep(d, _):
      theta = d.qpos[self._layer_qpos_adr]
      tau_mag = -k_detent * (0.75 * jp.sin(4.0 * theta) + 0.25 * jp.sin(8.0 * theta))
      d = d.replace(qfrc_applied=d.qfrc_applied.at[self._layer_dof_adr].set(tau_mag))
      d = mjx_env.step(self.mjx_model, d, servo_target, 1)
      return d, jp.abs(d.qpos[self._layer_qpos_adr])

    data, twist_samples = jax.lax.scan(_substep, state.data, None, length=self.n_substeps)

    cube_pos = data.site_xpos[self._cube_center_sid]
    palm_pos = data.site_xpos[self._palm_sid]
    cube_quat = math.normalize(data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7])
    cube_angvel = data.qvel[self._cube_dof_adr + 3 : self._cube_dof_adr + 6]
    hand_qpos = data.qpos[self._hand_qids]
    layer_twist = jp.abs(data.qpos[self._layer_qpos_adr])

    wrist_slip = jp.maximum(float(self._config.wrist_x_min) - cube_pos[0], 0.0)
    thumb_edge = cube_pos + jp.array([0.0, -0.025, 0.025])
    thumb_cue = jp.exp(-15.0 * jp.linalg.norm(data.site_xpos[self._f4_tip_sid] - thumb_edge))

    goal_quat = state.info["goal_quat"]
    ori_err = _quat_angle_err(cube_quat, goal_quat)
    prog = jp.clip((1.5707963 - ori_err) / 1.5707963, 0.0, 1.0)
    prev_max = state.info["max_prog"]
    new_max = jp.maximum(prev_max, prog)
    hwm_delta = jp.maximum(new_max - prev_max, 0.0)

    in_window = ori_err <= self._config.snap_tol_rad
    is_slow = jp.linalg.norm(cube_angvel) <= self._config.settle_vel_rad
    layer_clean = layer_twist <= float(self._config.settle_twist_rad)
    palm_dist = jp.linalg.norm(cube_pos - palm_pos)
    dropped = (cube_pos[2] < -0.02) | (palm_dist > 0.15) | ~jp.all(jp.isfinite(data.qpos))
    if phase4:
      dead_x = float(self._config.get("dead_wrist_x", 0.0))
      if dead_x > 0.0:
        dropped = dropped | (cube_pos[0] < dead_x)
    peak_twist = jp.maximum(jp.max(twist_samples), jp.abs(state.data.qpos[self._layer_qpos_adr]))
    twisted = (peak_twist if phase4 else layer_twist) >= float(self._config.max_twist_rad)
    done = (dropped | twisted).astype(jp.float32)
    settling = in_window & is_slow & layer_clean
    if phase4:
      min_x = float(self._config.get("completion_min_x", self._config.wrist_x_min - 0.002))
      if min_x > 0.0:
        settling &= cube_pos[0] >= min_x
      settling &= ~dropped & ~twisted
    settle_steps = jp.where(settling, state.info["settle_steps"] + 1, jp.array(0, dtype=jp.int32))
    completed = settle_steps >= int(self._config.settle_steps_req)

    cand_next_goal = math.normalize(math.quat_mul(self._q_delta_90, goal_quat))
    next_goal = jp.where(completed, cand_next_goal, goal_quat)
    next_err_after = _quat_angle_err(cube_quat, cand_next_goal)
    next_init_prog = jp.clip((1.5707963 - next_err_after) / 1.5707963, 0.0, 1.0)
    next_max_prog = jp.where(completed, next_init_prog, new_max)
    next_settle = jp.where(completed, jp.array(0, dtype=jp.int32), settle_steps)

    scales = self._config.reward_config.scales
    r_terms = {
        "hwm_progress": hwm_delta,
        "ori_cost": ori_err / 1.5707963,
        "thumb_cue": thumb_cue,
        "settle_hold": settling.astype(jp.float32),
        "completion": completed.astype(jp.float32),
        "wrist_guard": wrist_slip,
        "slice_twist": jp.square(layer_twist) if (phase4 or capture_single) else layer_twist,
        "action_rate": jp.sum(jp.square(action - state.info["last_act"])),
        "torques": jp.sum(jp.square(data.actuator_force)),
        "termination": done,
    }
    if phase4:
      if "goal_alignment" in scales:
        r_terms["goal_alignment"] = prog
      fwd_x_max = float(self._config.get("forward_x_max", 0.0))
      if fwd_x_max > 0.0:
        r_terms["forward"] = (cube_pos[0] < fwd_x_max).astype(jp.float32) * data.qvel[self._cube_dof_adr]
      else:
        r_terms["forward"] = state.info["rear_start"] * data.qvel[self._cube_dof_adr]
      prev_x = state.data.qpos[self._cube_qpos_adr]
      previous_wrist_slip = jp.maximum(float(self._config.wrist_x_min) - prev_x, 0.0)
      r_terms["wrist_progress"] = previous_wrist_slip - wrist_slip
    scaled = {k: v * scales[k] for k, v in r_terms.items()}
    reward = jp.clip(sum(scaled.values()), -50.0, 150.0)

    lvl = self._config.obs_noise.level
    sc = self._config.obs_noise.scales
    q_noise = lvl * sc.cube_ori * jax.random.normal(rng_q, (4,))
    noisy_quat = math.normalize(cube_quat + q_noise)
    gyro_quat = jp.where((step_num % 2) == 0, noisy_quat, state.info["gyro_quat"])

    noisy_qpos = hand_qpos + lvl * sc.joint_pos * jax.random.uniform(
        rng_j, (consts.NU,), minval=-1.0, maxval=1.0
    )
    if phase4:
      gyro_quat = hardware.update_gyro(rng_q, state.info, cube_quat, step_num, self.dt)
      noisy_qpos = hardware.noisy_joints(rng_j, hand_qpos)
    qpos_hist = jp.concatenate([noisy_qpos, state.info["qpos_hist"][:-consts.NU]])
    act_hist = jp.concatenate([action, state.info["act_hist"][:-consts.NU]])

    new_successes = state.info["successes"] + completed.astype(jp.float32)
    new_info = {
        **state.info,
        "rng": rng,
        "step": step_num,
        "goal_quat": next_goal,
        "gyro_quat": gyro_quat,
        "max_prog": next_max_prog,
        "settle_steps": next_settle,
        "last_act": action,
        "motor_targets": motor_targets,
        "qpos_hist": qpos_hist,
        "act_hist": act_hist,
        "successes": new_successes,
    }

    if phase4:
      new_info["target_buffer"] = target_buffer
    obs = self._get_obs(data, new_info, rng_obs)
    metrics = dict(state.metrics)
    for k, v in scaled.items():
      metrics[f"reward/{k}"] = v
    metrics["reward/success"] = completed.astype(jp.float32)
    metrics["ori_err_deg"] = ori_err * (180.0 / 3.14159265)
    metrics["layer_twist_deg"] = layer_twist * (180.0 / 3.14159265)
    metrics["successes"] = new_successes
    if phase4:
      metrics["dropped"] = dropped.astype(jp.float32)
      metrics["layer_slip"] = twisted.astype(jp.float32)

    return state.replace(
        data=data, obs=obs, reward=reward,
        done=(done.astype(bool) | completed).astype(done.dtype) if capture_single else done,
        metrics=metrics, info=new_info
    )



def phase4_yaw_neg_config() -> config_dict.ConfigDict:
  cfg = phase4_yaw_config()
  cfg.reset_pos_min = [0.072, -0.012, 0.0295]
  cfg.reset_pos_max = [0.096, 0.012, 0.050]
  cfg.forward_x_max = 0.082
  cfg.reward_config.scales.slice_twist = -19.5
  return cfg


class CubeFlipYawNegReal(CubeFlipYawReal):
  """Reorient the cube by a negative quarter-turn about Z."""

  AXIS = (0.0, 0.0, -1.0)

  def __init__(self, config=None, config_overrides=None):
    super().__init__(phase4_yaw_neg_config() if config is None else config, config_overrides)


def real_roll_config() -> config_dict.ConfigDict:
  cfg = real_config()
  cfg.snap_tol_rad = 0.35       # ~20 deg alignment window for +X roll
  cfg.settle_steps_req = 1      # score immediately on clean +90 deg landing
  cfg.settle_twist_rad = 0.20   # ~11.5 deg clean-hinge gate
  cfg.max_twist_rad = 0.70      # ~40 deg hard cap during exploration
  cfg.reward_config.scales.hwm_progress = 100.0
  cfg.reward_config.scales.ori_cost = -0.12     # -48/ep if frozen at 90 deg
  cfg.reward_config.scales.thumb_cue = 0.03     # guides f4 to upper -Y/+Z edge (non-farmable)
  cfg.reward_config.scales.slice_twist = -4.0
  cfg.reward_config.scales.termination = -75.0  # worse than -48 freeze (no suicide drops)
  return cfg

class CubeFlipRollReal(CubeFlipYawReal):
  """Roll the whole cube +90 deg around +X on an unlocked magnetic GAN i4 Leap without twisting U."""

  AXIS = (1.0, 0.0, 0.0)

  def __init__(
      self,
      config: config_dict.ConfigDict = real_roll_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    super().__init__(config=config, config_overrides=config_overrides)



class CubeFlipPitchReal(CubeFlipYawReal):
  """Pitch the whole cube -90 deg around Y on an unlocked magnetic GAN i4 Leap without twisting U."""

  AXIS = (0.0, -1.0, 0.0)

  def __init__(
      self,
      config: config_dict.ConfigDict = real_roll_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    super().__init__(config=config, config_overrides=config_overrides)


def domain_randomize_phase4(model: mjx.Model, rng: jax.Array):
  scene = CubeFlipYawReal(config_overrides={"impl": model.impl.value}).mj_model
  return hardware.randomize_model(model, rng, scene, gain_scale=hardware.CPU_GAIN_SCALE)


def domain_randomize_real(model: mjx.Model, rng: jax.Array):
  mj_model = CubeFlipYawReal(config=real_config()).mj_model
  cube_bid = mj_model.body("cube").id
  layer_bid = mj_model.body("cube_layer").id
  cube_gid = mj_model.geom("cube").id
  layer_gid = mj_model.geom("cube_layer_geom").id
  hinge_dof = int(mj_model.jnt_dofadr[mj_model.joint("layer_hinge").id])

  @jax.vmap
  def rand(rng):
    k1, k2, k3, k4 = jax.random.split(rng, 4)
    mass_scale = jax.random.uniform(k1, (), minval=0.85, maxval=1.15)
    body_mass = model.body_mass.at[cube_bid].multiply(mass_scale)
    body_mass = body_mass.at[layer_bid].multiply(mass_scale)

    fric_val = jax.random.uniform(k2, (), minval=0.25, maxval=0.50)
    geom_friction = model.geom_friction.at[cube_gid, 0].set(fric_val)
    geom_friction = geom_friction.at[layer_gid, 0].set(fric_val)

    floss_val = jax.random.uniform(k3, (), minval=0.0005, maxval=0.0020)
    dof_frictionloss = model.dof_frictionloss.at[hinge_dof].set(floss_val)

    kp_scale = jax.random.uniform(k4, (consts.NU,), minval=0.85, maxval=1.15)
    actuator_gainprm = model.actuator_gainprm.at[:, 0].multiply(kp_scale)
    actuator_biasprm = model.actuator_biasprm.at[:, 1].multiply(kp_scale)
    return body_mass, geom_friction, dof_frictionloss, actuator_gainprm, actuator_biasprm

  body_mass, geom_friction, dof_frictionloss, gainprm, biasprm = rand(rng)
  in_axes = jax.tree_util.tree_map(lambda x: None, model)
  in_axes = in_axes.tree_replace({
      "body_mass": 0,
      "geom_friction": 0,
      "dof_frictionloss": 0,
      "actuator_gainprm": 0,
      "actuator_biasprm": 0,
  })
  model = model.tree_replace({
      "body_mass": body_mass,
      "geom_friction": geom_friction,
      "dof_frictionloss": dof_frictionloss,
      "actuator_gainprm": gainprm,
      "actuator_biasprm": biasprm,
  })
  return model, in_axes
