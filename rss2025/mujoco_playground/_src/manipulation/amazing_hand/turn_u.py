"""Realistic +90-deg U-layer turn with GAN i4 Leap magnetic detents, stop-and-settle control, and zero-camera obs."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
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
      turn_step_rad=1.5707963,     # +90 deg (+pi/2)
      snap_tol_rad=0.18,           # ~10.3 deg settle window
      settle_vel_rad=1.2,          # max |u_vel| to count as settled
      settle_steps_req=6,          # 0.30 s crisp hold at +90 deg
      detent_min=0.003,            # loose magnetic speedcube (N*m)
      detent_max=0.009,            # strong GAN i4 Leap magnet (N*m)
      history_len=3,
      obs_noise=config_dict.create(
          level=1.0,
          scales=config_dict.create(
              joint_pos=0.02,
          ),
      ),
      reward_config=config_dict.create(
          scales=config_dict.create(
              hwm_progress=60.0,   # high-water-mark progress toward +90 deg
              settle_hold=4.0,     # pays while holding still inside +90 deg window
              completion=120.0,    # sparse bonus after 0.30 s crisp settle
              overshoot=-4.0,      # penalizes spinning past +90 deg
              base_angvel=-0.04,
              action_rate=-0.025,
              torques=-0.01,
              termination=-30.0,
          ),
      ),
      impl="warp",
      naconmax=60 * 1024,
      njmax=300,
  )


def real_config() -> config_dict.ConfigDict:
  cfg = default_config()
  cfg.phase4 = True
  cfg.max_action_delay = 2
  cfg.reset_history_between_moves = False
  cfg.spawn_table = "turn_u_reset_bank.npz"
  cfg.wrist_x_min = 0.084
  cfg.wrist_drift_floor = 0.080
  cfg.turns_per_episode = 0
  cfg.reset_x_range = [0.080, 0.096]
  cfg.reset_y_range = [-0.010, 0.010]
  cfg.reset_z_range = [0.047, 0.055]
  cfg.brake_requires_seat = False
  cfg.reward_config.scales.wrist_guard = -40.0
  cfg.reward_config.scales.wrist_progress = 0.0
  cfg.reward_config.scales.overshoot = -60.0
  cfg.reward_config.scales.brake = 5.0
  cfg.reward_config.scales.top_face_pose = -10.0
  cfg.reward_config.scales.backward_drift = 0.0
  cfg.reward_config.scales.forward_completion = 0.0
  return cfg


def _find_first_joint(mj_model, substrings: Tuple[str, ...]) -> Optional[int]:
  for i in range(mj_model.njnt):
    name = (mj_model.joint(i).name or "").lower()
    if any(s in name for s in substrings):
      return i
  return None


def _find_first_body(mj_model, substrings: Tuple[str, ...]) -> Optional[int]:
  for i in range(mj_model.nbody):
    name = (mj_model.body(i).name or "").lower()
    if any(s in name for s in substrings):
      return i
  return None


class CubeTurnU(amazing_hand_base.AmazingHandEnv):
  """Execute crisp, magnet-snapped +90 deg U-layer turns with zero-camera GAN i4 Leap observations."""

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    xml_path = (consts.ROOT_PATH / "xmls" / "scene_mjx_rubiks_U.xml").as_posix()
    super().__init__(
        xml_path=xml_path,
        config=config,
        config_overrides=config_overrides,
    )
    self._post_init()
    self._reset_bank = None

  def _post_init(self) -> None:
    self._hand_qids = jp.array(
        [self._mj_model.jnt_qposadr[self._mj_model.joint(n).id] for n in consts.JOINT_NAMES]
    )
    self._hand_dqids = jp.array(
        [self._mj_model.jnt_dofadr[self._mj_model.joint(n).id] for n in consts.JOINT_NAMES]
    )

    cube_jid = _find_first_joint(self._mj_model, ("cube_freejoint", "freejoint", "cube_free"))
    assert cube_jid is not None, "Could not find cube freejoint in scene_mjx_rubiks_U.xml"

    u_jid = _find_first_joint(self._mj_model, ("layer_hinge", "u_joint", "hinge_u", "turn_u", "u_hinge"))
    assert u_jid is not None, "Could not find layer_hinge in scene_mjx_rubiks_U.xml"
    self._u_joint_name = self._mj_model.joint(u_jid).name

    self._cube_qpos_adr = int(self._mj_model.jnt_qposadr[cube_jid])
    self._cube_dof_adr = int(self._mj_model.jnt_dofadr[cube_jid])
    self._u_qpos_adr = int(self._mj_model.jnt_qposadr[u_jid])
    self._u_dof_adr = int(self._mj_model.jnt_dofadr[u_jid])

    cube_bid = _find_first_body(self._mj_model, ("cube_base", "base_2_3", "bottom", "cube"))
    self._cube_bid = int(cube_bid if cube_bid is not None else 1)

    self._init_q = jp.array(self._mj_model.keyframe("home").qpos)
    self._default_pose = self._init_q[self._hand_qids]
    self._base_cube_pos = self._init_q[self._cube_qpos_adr : self._cube_qpos_adr + 3]
    self._lowers = jp.array(self._mj_model.actuator_ctrlrange[:, 0])
    self._uppers = jp.array(self._mj_model.actuator_ctrlrange[:, 1])

    self._palm_sid = self._mj_model.site("grasp_site").id
    self._tip_sids = jp.array(
        [self._mj_model.site(n).id for n in consts.FINGERTIP_NAMES]
    )
    try:
      self._cube_center_sid = self._mj_model.site("cube_center").id
    except KeyError:
      self._cube_center_sid = -1

  def _u_angle(self, data: mjx.Data) -> jax.Array:
    return data.qpos[self._u_qpos_adr]

  def _cube_pos(self, data: mjx.Data) -> jax.Array:
    if self._cube_center_sid >= 0:
      return data.site_xpos[self._cube_center_sid]
    return data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 3]

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, rng_hand, rng_pos, rng_ang, rng_det, rng_obs = jax.random.split(rng, 6)

    hand_q = jp.clip(
        self._default_pose + jax.random.uniform(rng_hand, (consts.NU,), minval=-0.10, maxval=0.10),
        self._lowers,
        self._uppers,
    )
    qpos = self._init_q.at[self._hand_qids].set(hand_q)

    pos_jitter = jax.random.uniform(
        rng_pos, (3,), minval=jp.array([-0.006, -0.006, -0.003]), maxval=jp.array([0.006, 0.006, 0.005])
    )
    cube_pos = self._base_cube_pos + pos_jitter
    if "reset_x_range" in self._config:
      lower = jp.array([self._config.reset_x_range[0], self._config.reset_y_range[0]])
      upper = jp.array([self._config.reset_x_range[1], self._config.reset_y_range[1]])
      xy = lower + (pos_jitter[:2] + 0.006) / 0.012 * (upper - lower)
      cube_pos = cube_pos.at[:2].set(xy)
      z_min, z_max = self._config.reset_z_range
      z = z_min + (pos_jitter[2] + 0.003) / 0.008 * (z_max - z_min)
      cube_pos = cube_pos.at[2].set(z)
    qpos = qpos.at[self._cube_qpos_adr : self._cube_qpos_adr + 3].set(cube_pos)
    qpos = qpos.at[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7].set(jp.array([1.0, 0.0, 0.0, 0.0]))

    u_init = jax.random.uniform(rng_ang, (), minval=-0.05, maxval=0.05)
    if self._reset_bank is not None:
      bank_qpos, bank_ctrl, bank_pos = self._reset_bank
      idx = jax.random.randint(rng_pos, (), 0, bank_pos.shape[0])
      qpos = qpos.at[:68].set(bank_qpos[idx])
      qpos = qpos.at[self._cube_qpos_adr : self._cube_qpos_adr + 3].set(bank_pos[idx])
      hand_q = bank_ctrl[idx]
      u_init *= 0.4
    qpos = qpos.at[self._u_qpos_adr].set(u_init)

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

    k_detent = jax.random.uniform(
        rng_det, (), minval=float(self._config.detent_min), maxval=float(self._config.detent_max)
    )
    cube_quat = data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7]

    h_len = int(self._config.history_len)
    info = {
        "rng": rng,
        "step": jp.array(0, dtype=jp.int32),
        "turn_step": jp.array(0, dtype=jp.int32),
        "turn_start_ang": u_init,
        "target_ang": u_init + float(self._config.turn_step_rad),
        "max_prog": jp.array(0.0),
        "settle_steps": jp.array(0, dtype=jp.int32),
        "k_detent": k_detent,
        "gyro_quat": cube_quat,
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
        "reward/overshoot": jp.zeros(()),
        "reward/base_angvel": jp.zeros(()),
        "reward/action_rate": jp.zeros(()),
        "reward/torques": jp.zeros(()),
        "reward/termination": jp.zeros(()),
        "reward/success": jp.zeros(()),
        "u_angle_deg": jp.zeros(()),
        "max_prog": jp.zeros(()),
        "successes": jp.zeros(()),
    }
    return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    rng, rng_j, rng_obs = jax.random.split(state.info["rng"], 3)
    step_num = state.info["step"] + 1

    delta = action * self._config.action_scale
    motor_targets = jp.clip(state.info["motor_targets"] + delta, self._lowers, self._uppers)
    motor_targets = (
        self._config.ema_alpha * motor_targets
        + (1.0 - self._config.ema_alpha) * state.info["motor_targets"]
    )

    # Apply realistic GAN i4 Leap dipole magnetic detent torque on layer_hinge
    theta = state.data.qpos[self._u_qpos_adr]
    tau_mag = -state.info["k_detent"] * (0.75 * jp.sin(4.0 * theta) + 0.25 * jp.sin(8.0 * theta))
    data_in = state.data.replace(
        qfrc_applied=state.data.qfrc_applied.at[self._u_dof_adr].set(tau_mag)
    )

    data = mjx_env.step(self.mjx_model, data_in, motor_targets, self.n_substeps)

    cube_pos = self._cube_pos(data)
    palm_pos = data.site_xpos[self._palm_sid]
    cube_angvel = data.qvel[self._cube_dof_adr + 3 : self._cube_dof_adr + 6]
    hand_qpos = data.qpos[self._hand_qids]

    u_ang = self._u_angle(data)
    u_vel = data.qvel[self._u_dof_adr]
    turn_step = float(self._config.turn_step_rad)
    turn_start = state.info["turn_start_ang"]
    target_ang = state.info["target_ang"]

    prog = jp.clip((u_ang - turn_start) / turn_step, 0.0, 1.0)
    prev_max = state.info["max_prog"]
    new_max = jp.maximum(prev_max, prog)
    hwm_delta = jp.maximum(new_max - prev_max, 0.0)

    # Crisp stop-and-settle inside +90 deg window
    in_window = jp.abs(u_ang - target_ang) <= self._config.snap_tol_rad
    is_slow = jp.abs(u_vel) <= self._config.settle_vel_rad
    settling = in_window & is_slow
    settle_steps = jp.where(settling, state.info["settle_steps"] + 1, jp.array(0, dtype=jp.int32))
    completed = settle_steps >= int(self._config.settle_steps_req)

    # Penalize overshooting past +90 deg + snap tolerance
    overshoot = jp.maximum(u_ang - (target_ang + self._config.snap_tol_rad), 0.0)

    next_start = jp.where(completed, target_ang, turn_start)
    next_target = jp.where(completed, target_ang + turn_step, target_ang)
    next_max_prog = jp.where(completed, jp.array(0.0), new_max)
    next_settle = jp.where(completed, jp.array(0, dtype=jp.int32), settle_steps)
    next_turn_step = jp.where(completed, jp.array(0, dtype=jp.int32), state.info["turn_step"] + 1)

    palm_dist = jp.linalg.norm(cube_pos - palm_pos)
    dropped = (cube_pos[2] < -0.02) | (palm_dist > 0.15) | jp.any(jp.isnan(data.qpos))
    done = dropped.astype(jp.float32)

    scales = self._config.reward_config.scales
    r_terms = {
        "hwm_progress": hwm_delta,
        "settle_hold": settling.astype(jp.float32),
        "completion": completed.astype(jp.float32),
        "overshoot": overshoot,
        "base_angvel": jp.sum(jp.square(cube_angvel)),
        "action_rate": jp.sum(jp.square(action - state.info["last_act"])),
        "torques": jp.sum(jp.square(data.actuator_force)),
        "termination": done,
    }
    scaled = {k: v * scales[k] for k, v in r_terms.items()}
    reward = jp.clip(sum(scaled.values()), -50.0, 150.0)

    # 10 Hz BLE gyro update (every 2 control steps at 20 Hz)
    live_quat = data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7]
    gyro_quat = jp.where((step_num % 2) == 0, live_quat, state.info["gyro_quat"])

    lvl = self._config.obs_noise.level
    sc = self._config.obs_noise.scales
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
        "turn_step": next_turn_step,
        "turn_start_ang": next_start,
        "target_ang": next_target,
        "max_prog": next_max_prog,
        "settle_steps": next_settle,
        "gyro_quat": gyro_quat,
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
    metrics["u_angle_deg"] = u_ang * (180.0 / 3.14159265)
    metrics["max_prog"] = new_max
    metrics["successes"] = new_successes

    return state.replace(
        data=data, obs=obs, reward=reward, done=done, metrics=metrics, info=new_info
    )

  def _get_obs(
      self, data: mjx.Data, info: Dict[str, Any], rng: jax.Array
  ) -> Dict[str, jax.Array]:
    del rng
    # 54-dim zero-camera GAN i4 Leap Actor obs: 24 qpos_hist + 24 act_hist + 4 gyro_quat + 2 cmd/time
    turn_time = jp.clip(info["turn_step"].astype(jp.float32) / 100.0, 0.0, 1.0)
    state_obs = jp.concatenate([
        info["qpos_hist"],
        info["act_hist"],
        info["gyro_quat"],
        jp.array([np.sign(self._config.turn_step_rad), turn_time]),
    ])

    hand_qvel = data.qvel[self._hand_dqids]
    cube_pos = self._cube_pos(data)
    palm_pos = data.site_xpos[self._palm_sid]
    cube_rel_pos = cube_pos - palm_pos
    cube_quat = data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7]
    u_ang = self._u_angle(data)
    u_err = info["target_ang"] - u_ang
    u_vel = data.qvel[self._u_dof_adr]
    cube_linvel = data.qvel[self._cube_dof_adr : self._cube_dof_adr + 3]
    cube_angvel = data.qvel[self._cube_dof_adr + 3 : self._cube_dof_adr + 6]
    tips_rel_cube = (data.site_xpos[self._tip_sids] - cube_pos).ravel()

    priv_obs = jp.concatenate([
        state_obs,
        cube_rel_pos,
        cube_quat,
        jp.array([u_ang, u_err, u_vel, info["max_prog"], info["k_detent"], info["settle_steps"].astype(jp.float32)]),
        hand_qvel,
        cube_linvel,
        cube_angvel,
        tips_rel_cube,
        data.actuator_force,
    ])
    return {"state": state_obs, "privileged_state": priv_obs}


def domain_randomize(model: mjx.Model, rng: jax.Array):
  mj_model = CubeTurnU().mj_model
  cube_bid = _find_first_body(mj_model, ("cube_base", "base_2_3", "bottom", "cube")) or 1

  @jax.vmap
  def rand(rng):
    k1, k2 = jax.random.split(rng, 2)
    body_mass = model.body_mass.at[cube_bid].multiply(
        jax.random.uniform(k1, (), minval=0.80, maxval=1.20)
    )
    kp_scale = jax.random.uniform(k2, (consts.NU,), minval=0.85, maxval=1.15)
    actuator_gainprm = model.actuator_gainprm.at[:, 0].multiply(kp_scale)
    actuator_biasprm = model.actuator_biasprm.at[:, 1].multiply(kp_scale)
    return body_mass, actuator_gainprm, actuator_biasprm

  body_mass, gainprm, biasprm = rand(rng)
  in_axes = jax.tree_util.tree_map(lambda x: None, model)
  in_axes = in_axes.tree_replace({
      "body_mass": 0,
      "actuator_gainprm": 0,
      "actuator_biasprm": 0,
  })
  model = model.tree_replace({
      "body_mass": body_mass,
      "actuator_gainprm": gainprm,
      "actuator_biasprm": biasprm,
  })
  return model, in_axes


class CubeTurnUReal(CubeTurnU):
  """TurnU with hardware variation, palm seating, and detent capture."""

  def __init__(self, config=None, config_overrides=None):
    super().__init__(real_config() if config is None else config, config_overrides)
    if spawn_table := self._config.get("spawn_table"):
      with np.load(Path(__file__).with_name(spawn_table)) as bank:
        self._reset_bank = tuple(
            jp.asarray(bank[key], dtype=jp.float32) for key in ("qpos68", "ctrl8", "pos3")
        )
    hardware.configure_nominal(self._mj_model)
    self._mjx_model = mjx_env.put_model(self._mj_model, impl=self._config.impl)

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, hardware_rng, encoder_rng = jax.random.split(rng, 3)
    state = super().reset(rng)
    info = {
        **state.info,
        **hardware.reset_info(
            hardware_rng, state.data.ctrl, state.info["gyro_quat"],
            max_delay=int(self._config.get("max_action_delay", 2)),
        ),
        "turn_start_ang": jp.zeros(()),
        "target_ang": jp.asarray(self._config.turn_step_rad),
    }
    if self._config.get("reset_history_between_moves", False):
      info["move_step"] = jp.zeros((), dtype=jp.int32)
      info["move_turns_left"] = jax.random.randint(jax.random.fold_in(rng, 1), (), 1, 4)
    info["qpos_hist"] = jp.tile(
        hardware.noisy_joints(encoder_rng, state.data.qpos[self._hand_qids]),
        self._config.history_len,
    )
    metrics = {
        **state.metrics,
        "reward/wrist_guard": jp.zeros(()),
        "reward/wrist_progress": jp.zeros(()),
        "reward/brake": jp.zeros(()),
        "reward/top_face_pose": jp.zeros(()),
        "reward/backward_drift": jp.zeros(()),
        "reward/forward_completion": jp.zeros(()),
        "dropped": jp.zeros(()),
        "detent_overshoot": jp.zeros(()),
    }
    return state.replace(info=info, metrics=metrics, obs=self._get_obs(state.data, info, rng))

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    rng, rng_j, rng_obs, gyro_rng = jax.random.split(state.info["rng"], 4)
    step_num = state.info["step"] + 1

    delta = action * self._config.action_scale
    motor_targets = jp.clip(state.info["motor_targets"] + delta, self._lowers, self._uppers)
    motor_targets = (
        self._config.ema_alpha * motor_targets
        + (1.0 - self._config.ema_alpha) * state.info["motor_targets"]
    )

    servo_target, target_buffer = hardware.dequeue(
        state.info, motor_targets, state.data.ctrl, self.dt
    )
    turn_start = state.info["turn_start_ang"]
    turn_step = float(self._config.turn_step_rad)
    direction = 1.0 if turn_step > 0 else -1.0
    overshoot_limit = (hardware.TURN_OVERSHOOT_LIMIT_RAD if direction > 0
                       else abs(turn_step) + np.deg2rad(15.0))

    # Apply GAN i4 Leap magnetic detent torque at every 5 ms physics substep
    k_detent = state.info["k_detent"]
    def _advance(d):
      theta = d.qpos[self._u_qpos_adr]
      tau_mag = -k_detent * (0.75 * jp.sin(4.0 * theta) + 0.25 * jp.sin(8.0 * theta))
      d = d.replace(qfrc_applied=d.qfrc_applied.at[self._u_dof_adr].set(tau_mag))
      return mjx_env.step(self.mjx_model, d, servo_target, 1)

    def _substep(d, _):
      # Warp steps the batch together. Hold the terminal pose and clock for
      # worlds that crossed the boundary while other worlds finish this scan.
      stopped = direction * (d.qpos[self._u_qpos_adr] - turn_start) >= overshoot_limit
      stepped = _advance(d)
      return stepped.replace(
          qpos=jp.where(stopped, d.qpos, stepped.qpos),
          qvel=jp.where(stopped, d.qvel, stepped.qvel),
          time=jp.where(stopped, d.time, stepped.time),
          site_xpos=jp.where(stopped, d.site_xpos, stepped.site_xpos),
          actuator_force=jp.where(stopped, d.actuator_force, stepped.actuator_force),
      ), None

    data, _ = jax.lax.scan(_substep, state.data, None, length=self.n_substeps)

    cube_pos = self._cube_pos(data)
    palm_pos = data.site_xpos[self._palm_sid]
    cube_angvel = data.qvel[self._cube_dof_adr + 3 : self._cube_dof_adr + 6]
    hand_qpos = data.qpos[self._hand_qids]

    u_ang = self._u_angle(data)
    u_vel = data.qvel[self._u_dof_adr]
    target_ang = state.info["target_ang"]

    prog = jp.clip((u_ang - turn_start) / turn_step, 0.0, 1.0)
    prev_max = state.info["max_prog"]
    new_max = jp.maximum(prev_max, prog)
    hwm_delta = jp.maximum(new_max - prev_max, 0.0)

    in_window = jp.abs(u_ang - target_ang) <= self._config.snap_tol_rad
    is_slow = jp.abs(u_vel) <= self._config.settle_vel_rad
    palm_dist = jp.linalg.norm(cube_pos - palm_pos)
    dropped = (cube_pos[2] < -0.02) | (palm_dist > 0.15) | ~jp.all(jp.isfinite(data.qpos))
    detent_overshoot = direction * (u_ang - turn_start) >= overshoot_limit
    done = (dropped | detent_overshoot).astype(jp.float32)
    seated = cube_pos[0] >= float(self._config.wrist_x_min) - 0.002
    live_quat = data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7]
    # Compare with upright cardinal orientations, as the solver does at handoff.
    w, z = jp.abs(live_quat[jp.array([0, 3])])
    upright_alignment = jp.maximum(jp.maximum(w, z), (w + z) / jp.sqrt(2.0))
    top_face_error = jp.maximum(1.0 - jp.square(upright_alignment), 0.0)
    top_face_aligned = upright_alignment >= jp.cos(jp.deg2rad(10.0))
    settling = in_window & is_slow & seated & top_face_aligned & ~dropped & ~detent_overshoot
    settle_steps = jp.where(settling, state.info["settle_steps"] + 1, jp.array(0, dtype=jp.int32))
    completed = settle_steps >= int(self._config.settle_steps_req)

    relative_angle = direction * (u_ang - turn_start)
    overshoot = jp.square(jp.maximum(relative_angle - 1.71, 0.0))
    brake = (relative_angle >= 1.466) & (relative_angle <= 1.675)
    if self._config.brake_requires_seat:
      brake &= seated
    wrist_deficit = jp.maximum(float(self._config.wrist_x_min) - cube_pos[0], 0.0)
    prev_x = state.data.qpos[self._cube_qpos_adr]
    wrist_progress = jp.maximum(float(self._config.wrist_x_min) - prev_x, 0.0) - wrist_deficit
    drift_floor = float(self._config.get("wrist_drift_floor", 0.080))
    backward_drift = jp.square(jp.maximum(drift_floor - cube_pos[0], 0.0) / 0.010)
    forward_completion = completed & (cube_pos[0] >= 0.084)

    next_start = jp.where(completed, target_ang, turn_start)
    next_target = jp.where(completed, target_ang + turn_step, target_ang)
    next_max_prog = jp.where(completed, jp.array(0.0), new_max)
    next_settle = jp.where(completed, jp.array(0, dtype=jp.int32), settle_steps)
    next_turn_step = jp.where(completed, jp.array(0, dtype=jp.int32), state.info["turn_step"] + 1)

    scales = self._config.reward_config.scales
    r_terms = {
        "hwm_progress": hwm_delta,
        "settle_hold": settling.astype(jp.float32),
        "completion": completed.astype(jp.float32),
        "overshoot": overshoot,
        "brake": brake * jp.exp(-jp.square(u_vel) / 1.5),
        "wrist_guard": wrist_deficit,
        "wrist_progress": wrist_progress,
        "top_face_pose": top_face_error,
        "backward_drift": backward_drift,
        "forward_completion": forward_completion.astype(jp.float32),
        "base_angvel": jp.sum(jp.square(cube_angvel)),
        "action_rate": jp.sum(jp.square(action - state.info["last_act"])),
        "torques": jp.sum(jp.square(data.actuator_force)),
        "termination": done,
    }
    scaled = {k: v * scales[k] for k, v in r_terms.items()}
    reward = jp.clip(sum(scaled.values()), -50.0, 150.0)

    gyro_quat = hardware.update_gyro(gyro_rng, state.info, live_quat, step_num, self.dt)
    noisy_qpos = hardware.noisy_joints(rng_j, hand_qpos)
    qpos_hist = jp.concatenate([noisy_qpos, state.info["qpos_hist"][:-consts.NU]])
    act_hist = jp.concatenate([action, state.info["act_hist"][:-consts.NU]])

    new_successes = state.info["successes"] + completed.astype(jp.float32)
    turns_per_episode = int(self._config.get("turns_per_episode", 0))
    if turns_per_episode > 0:
      done = jp.maximum(done, (new_successes >= turns_per_episode).astype(jp.float32))
    new_info = {
        **state.info,
        "rng": rng,
        "step": step_num,
        "turn_step": next_turn_step,
        "turn_start_ang": next_start,
        "target_ang": next_target,
        "max_prog": next_max_prog,
        "settle_steps": next_settle,
        "gyro_quat": gyro_quat,
        "last_act": action,
        "motor_targets": motor_targets,
        "target_buffer": target_buffer,
        "qpos_hist": qpos_hist,
        "act_hist": act_hist,
        "successes": new_successes,
    }
    if self._config.get("reset_history_between_moves", False):
      # The supervisor keeps physical state but starts a new observation history
      # after a complete solver move of one, two, or three quarter-turns.
      turns_left = state.info["move_turns_left"] - completed.astype(jp.int32)
      new_move = turns_left == 0
      move_step = state.info["move_step"] + 1
      next_move_count = jax.random.randint(jax.random.fold_in(rng, 1), (), 1, 4)
      sampled_gyro = hardware.update_gyro(gyro_rng, state.info, live_quat, move_step, self.dt)
      new_info.update(
          move_step=jp.where(new_move, 0, move_step),
          move_turns_left=jp.where(new_move, next_move_count, turns_left),
          qpos_hist=jp.where(new_move, jp.tile(noisy_qpos, self._config.history_len), qpos_hist),
          act_hist=jp.where(new_move, jp.zeros_like(act_hist), act_hist),
          gyro_quat=jp.where(new_move, hardware.sample_gyro(gyro_rng, live_quat, 0.0), sampled_gyro),
      )

    obs = self._get_obs(data, new_info, rng_obs)
    metrics = dict(state.metrics)
    for k, v in scaled.items():
      metrics[f"reward/{k}"] = v
    metrics["reward/success"] = completed.astype(jp.float32)
    metrics["u_angle_deg"] = u_ang * (180.0 / 3.14159265)
    metrics["max_prog"] = new_max
    metrics["successes"] = new_successes
    metrics["dropped"] = dropped.astype(jp.float32)
    metrics["detent_overshoot"] = detent_overshoot.astype(jp.float32)

    return state.replace(
        data=data, obs=obs, reward=reward, done=done, metrics=metrics, info=new_info
    )


def neg_real_config() -> config_dict.ConfigDict:
  cfg = real_config()
  cfg.turn_step_rad = -np.pi / 2.0
  cfg.spawn_table = "turn_u_neg_reset_bank.npz"
  cfg.reset_x_range = [0.078, 0.098]
  return cfg


class CubeTurnU_NegReal(CubeTurnUReal):
  """Clockwise quarter-turn with the shared 54-feature hardware actor."""

  def __init__(self, config=None, config_overrides=None):
    super().__init__(neg_real_config() if config is None else config, config_overrides)


def domain_randomize_real(model: mjx.Model, rng: jax.Array):
  scene = CubeTurnUReal(config_overrides={"impl": model.impl.value, "spawn_table": ""}).mj_model
  return hardware.randomize_model(model, rng, scene, gain_scale=hardware.CPU_GAIN_SCALE)
