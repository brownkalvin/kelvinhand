"""Reorient task for Pollen Robotics Amazing Hand (56mm cube, palm-up)."""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
from mujoco.mjx._src import math
import numpy as np

from mujoco_playground._src import mjx_env
from mujoco_playground._src import reward
from mujoco_playground._src.manipulation.amazing_hand import amazing_hand_constants as consts
from mujoco_playground._src.manipulation.amazing_hand import base as amazing_hand_base
from mujoco_playground._src.manipulation.amazing_hand import hardware


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.05,
      sim_dt=0.005,
      action_scale=0.5,
      action_repeat=1,
      ema_alpha=1.0,
      episode_length=1000,
      success_threshold=0.15,
      history_len=3,
      roll90=config_dict.create(enabled=False),
      obs_noise=config_dict.create(
          level=1.0,
          scales=config_dict.create(
              joint_pos=0.05,
              cube_pos=0.02,
              cube_ori=0.04,
          ),
          random_ori_injection_prob=0.0,
      ),
      reward_config=config_dict.create(
          scales=config_dict.create(
              orientation=5.0,
              ori_progress=2.0,
              position=0.5,
              termination=-100.0,
              hand_pose=-0.02,
              action_rate=-0.001,
              joint_vel=0.0,
              energy=-1e-3,
              stagnation=-1.5,
          ),
          success_reward=100.0,
      ),
      pert_config=config_dict.create(
          enable=False,
          linear_velocity_pert=[0.0, 3.0],
          angular_velocity_pert=[0.0, 0.5],
          pert_duration_steps=[1, 100],
          pert_wait_steps=[60, 150],
      ),
      impl="warp",
      naconmax=30 * 2048,
      njmax=180,
  )


class CubeReorient(amazing_hand_base.AmazingHandEnv):
  """Reorient a 56mm cube to match a goal orientation with the Amazing Hand."""

  def __init__(
      self,
      config: Optional[config_dict.ConfigDict] = None,
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
      xml_path: Optional[str] = None,
  ):
    super().__init__(
        xml_path=xml_path or consts.CUBE_XML.as_posix(),
        config=default_config() if config is None else config,
        config_overrides=config_overrides,
    )
    self._post_init()

  @property
  def _roll90_enabled(self) -> bool:
    return self._config.get("roll90", {}).get("enabled", False)

  def _load_mj_model(self, xml_path: str) -> mujoco.MjModel:
    if not self._roll90_enabled:
      return super()._load_mj_model(xml_path)
    # Restore the contact geometry used to train the reorientation checkpoint.
    spec = mujoco.MjSpec.from_file(xml_path)
    for name in ("f1_mid_col", "f2_mid_col", "f3_mid_col", "f4_mid_col"):
      geom = spec.geom(name)
      if geom is not None:
        spec.delete(geom)
    return spec.compile()

  def _post_init(self) -> None:
    home_key = self._mj_model.keyframe("home")
    self._init_q = jp.array(home_key.qpos, dtype=float)
    self._init_ctrl = jp.array(home_key.ctrl, dtype=float)
    self._init_mpos = jp.array(home_key.mpos, dtype=float)
    self._init_mquat = jp.array(home_key.mquat, dtype=float)
    self._lowers = jp.array(self._mj_model.actuator_ctrlrange[:, 0], dtype=float)
    self._uppers = jp.array(self._mj_model.actuator_ctrlrange[:, 1], dtype=float)
    self._hand_qids = mjx_env.get_qpos_ids(self.mj_model, consts.JOINT_NAMES)
    self._hand_dqids = mjx_env.get_qvel_ids(self.mj_model, consts.JOINT_NAMES)
    self._cube_qids = mjx_env.get_qpos_ids(self.mj_model, ["cube_freejoint"])
    self._cube_body_id = self._mj_model.body("cube").id
    self._cube_mass = self._mj_model.body_subtreemass[self._cube_body_id]
    self._default_pose = self._init_q[self._hand_qids]
    self._init_cube_pos = self._init_q[self._cube_qids[:3]]
    if self._roll90_enabled:
      home_data = mujoco.MjData(self.mj_model)
      mujoco.mj_resetDataKeyframe(self.mj_model, home_data, home_key.id)
      mujoco.mj_forward(self.mj_model, home_data)
      self._home_sensors = jp.array(home_data.sensordata)
      self._reset_pose_sensors = {}
      for name in ("cube_position", "cube_orientation", "cube_goal_orientation"):
        sensor = self.mj_model.sensor(name)
        start = int(sensor.adr[0])
        self._reset_pose_sensors[name] = slice(start, start + int(sensor.dim[0]))

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, goal_rng = jax.random.split(rng)

    # Start from the constraint-consistent closed-chain home keyframe and jitter motor targets.
    rng, ctrl_rng = jax.random.split(rng)
    init_ctrl = jp.clip(
        self._init_ctrl + 0.05 * jax.random.normal(ctrl_rng, (consts.NU,)),
        self._lowers,
        self._uppers,
    )

    # Randomize initial cube pose gently inside the finger cradle.
    rng, p_rng, quat_rng = jax.random.split(rng, 3)
    if self._roll90_enabled:
      goal_quat = math.axis_angle_to_quat(jp.array([1.0, 0.0, 0.0]), jp.pi / 2.0)
      axis_rng, angle_rng = jax.random.split(quat_rng)
      axis = math.normalize(jax.random.normal(axis_rng, (3,)))
      angle = jax.random.uniform(angle_rng, (), minval=-0.1, maxval=0.1)
      start_quat = math.axis_angle_to_quat(axis, angle)
      start_pos = jp.array([0.098, 0.002, 0.048]) + jax.random.uniform(
          p_rng, (3,), minval=jp.array([-0.005, -0.005, -0.003]),
          maxval=jp.array([0.005, 0.005, 0.005]),
      )
    else:
      goal_quat = amazing_hand_base.uniform_quat(goal_rng)
      start_quat = amazing_hand_base.uniform_quat(quat_rng)
      start_pos = self._init_cube_pos + jax.random.uniform(
          p_rng, (3,), minval=-0.008, maxval=0.008
      )
    q_cube = jp.concatenate([start_pos, start_quat])

    qpos = self._init_q.at[self._cube_qids].set(q_cube)
    qvel = jp.zeros(self.mjx_model.nv)

    data = mjx_env.make_data(
        self._mj_model,
        qpos=qpos,
        ctrl=init_ctrl,
        qvel=qvel,
        mocap_pos=self._init_mpos,
        mocap_quat=goal_quat,
        impl=self._mjx_model.impl.value,
        naconmax=self._config.naconmax,
        njmax=self._config.njmax,
    )
    if self._roll90_enabled:
      # Populate the first policy observation without running physics at reset.
      indices = self._reset_pose_sensors
      sensors = self._home_sensors.at[indices["cube_position"]].set(start_pos)
      sensors = sensors.at[indices["cube_orientation"]].set(start_quat)
      sensors = sensors.at[indices["cube_goal_orientation"]].set(goal_quat)
      data = data.replace(sensordata=sensors)

    rng, pert1, pert2, pert3 = jax.random.split(rng, 4)
    pert_wait_steps = jax.random.randint(
        pert1,
        (1,),
        minval=self._config.pert_config.pert_wait_steps[0],
        maxval=self._config.pert_config.pert_wait_steps[1],
    )
    pert_duration_steps = jax.random.randint(
        pert2,
        (1,),
        minval=self._config.pert_config.pert_duration_steps[0],
        maxval=self._config.pert_config.pert_duration_steps[1],
    )
    pert_lin = jax.random.uniform(
        pert3,
        minval=self._config.pert_config.linear_velocity_pert[0],
        maxval=self._config.pert_config.linear_velocity_pert[1],
    )
    pert_ang = jax.random.uniform(
        pert3,
        minval=self._config.pert_config.angular_velocity_pert[0],
        maxval=self._config.pert_config.angular_velocity_pert[1],
    )
    pert_velocity = jp.array([pert_lin] * 3 + [pert_ang] * 3)

    info = {
        "rng": rng,
        "step": 0,
        "steps_since_last_success": 0,
        "success_count": 0,
        "last_act": jp.zeros(self.mjx_model.nu),
        "last_last_act": jp.zeros(self.mjx_model.nu),
        "motor_targets": data.ctrl,
        "qpos_error_history": jp.zeros(self._config.history_len * consts.NU),
        "cube_pos_error_history": jp.zeros(self._config.history_len * 3),
        "cube_ori_error_history": jp.zeros(self._config.history_len * 6),
        "goal_quat_dquat": jp.zeros(3),
        "pert_wait_steps": pert_wait_steps,
        "pert_duration_steps": pert_duration_steps,
        "pert_vel": pert_velocity,
        "pert_dir": jp.zeros(6, dtype=float),
        "last_pert_step": jp.array([-jp.inf], dtype=float),
    }

    metrics = {}
    for k in self._config.reward_config.scales.keys():
      metrics[f"reward/{k}"] = jp.zeros(())
    metrics["reward/success"] = jp.zeros((), dtype=float)
    metrics["steps_since_last_success"] = 0
    metrics["success_count"] = 0
    if self._roll90_enabled:
      info["settle_steps"] = jp.zeros((), dtype=jp.int32)
      metrics["dropped"] = jp.zeros(())

    obs = self._get_obs(data, info)
    reward_val, done = jp.zeros(2)
    return mjx_env.State(data, obs, reward_val, done, metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    if self._config.pert_config.enable:
      state = self._maybe_apply_perturbation(state, state.info["rng"])

    delta = action * self._config.action_scale
    motor_targets = state.data.ctrl + delta
    motor_targets = jp.clip(motor_targets, self._lowers, self._uppers)
    motor_targets = (
        self._config.ema_alpha * motor_targets
        + (1 - self._config.ema_alpha) * state.info["motor_targets"]
    )

    prev_ori_error = self._cube_orientation_error(state.data)
    data = mjx_env.step(
        self.mjx_model, state.data, motor_targets, self.n_substeps
    )
    state.info["motor_targets"] = motor_targets

    ori_error = self._cube_orientation_error(data)
    done = self._get_termination(data, state.info)
    if self._roll90_enabled:
      speed = jp.linalg.norm(self.get_cube_angvel(data))
      settled = (ori_error <= 0.35) & (speed <= 2.2) & ~done
      state.info["settle_steps"] = jp.where(
          settled, state.info["settle_steps"] + 1, 0
      )
      success = state.info["settle_steps"] == 2
      state.metrics["dropped"] = done.astype(float)
    else:
      success = ori_error < self._config.success_threshold
    state.info["steps_since_last_success"] = jp.where(
        success, 0, state.info["steps_since_last_success"] + 1
    )
    state.info["success_count"] = jp.where(
        success, state.info["success_count"] + 1, state.info["success_count"]
    )
    state.metrics["steps_since_last_success"] = state.info[
        "steps_since_last_success"
    ]
    state.metrics["success_count"] = state.info["success_count"]

    obs = self._get_obs(data, state.info)

    rewards = self._get_reward(data, action, state.info, state.metrics, done, prev_ori_error)
    rewards = {
        k: v * self._config.reward_config.scales[k] for k, v in rewards.items()
    }
    reward_val = sum(rewards.values()) * self.dt

    if self._roll90_enabled:
      done = done | success
    else:
      # Sample a new goal orientation after success.
      state.info["rng"], goal_rng = jax.random.split(state.info["rng"])
      state.info["goal_quat_dquat"] = jp.where(
          success,
          3 + jax.random.uniform(goal_rng, (3,), minval=-2, maxval=2),
          state.info["goal_quat_dquat"] * 0.8,
      )
      goal_quat = math.quat_integrate(
          state.data.mocap_quat[0],
          state.info["goal_quat_dquat"],
          2 * jp.array(self.dt),
      )
      data = data.replace(mocap_quat=jp.array([goal_quat]))
    state.metrics["reward/success"] = success.astype(float)
    reward_val += success * self._config.reward_config.success_reward

    state.info["step"] += 1
    state.info["last_last_act"] = state.info["last_act"]
    state.info["last_act"] = action
    for k, v in rewards.items():
      state.metrics[f"reward/{k}"] = v

    done = done.astype(reward_val.dtype)
    return state.replace(data=data, obs=obs, reward=reward_val, done=done)

  def _get_termination(self, data: mjx.Data, info: dict[str, Any]) -> jax.Array:
    del info
    cube_pos = self.get_cube_position(data)
    palm_pos = self.get_palm_position(data)
    fall_termination = (cube_pos[2] < -0.04) | (
        jp.linalg.norm(cube_pos - palm_pos) > 0.16
    )
    nans = jp.any(jp.isnan(data.qpos)) | jp.any(jp.isnan(data.qvel))
    return fall_termination | nans

  def _get_obs(
      self, data: mjx.Data, info: dict[str, Any]
  ) -> mjx_env.Observation:
    joint_angles = data.qpos[self._hand_qids]
    info["rng"], noise_rng = jax.random.split(info["rng"])
    noisy_joint_angles = (
        joint_angles
        + (2 * jax.random.uniform(noise_rng, shape=joint_angles.shape) - 1)
        * self._config.obs_noise.level
        * self._config.obs_noise.scales.joint_pos
    )

    qpos_error_history = (
        jp.roll(info["qpos_error_history"], consts.NU)
        .at[:consts.NU]
        .set(noisy_joint_angles - info["motor_targets"])
    )
    info["qpos_error_history"] = qpos_error_history

    def _get_cube_pose(data: mjx.Data) -> jax.Array:
      cube_pos = self.get_cube_position(data)
      cube_quat = self.get_cube_orientation(data)
      info["rng"], pos_rng, ori_rng = jax.random.split(info["rng"], 3)
      noisy_cube_quat = math.normalize(
          cube_quat
          + jax.random.normal(ori_rng, shape=(4,))
          * self._config.obs_noise.level
          * self._config.obs_noise.scales.cube_ori
      )
      noisy_cube_pos = (
          cube_pos
          + (2 * jax.random.uniform(pos_rng, shape=cube_pos.shape) - 1)
          * self._config.obs_noise.level
          * self._config.obs_noise.scales.cube_pos
      )
      return jp.concatenate([noisy_cube_pos, noisy_cube_quat])

    noisy_pose = _get_cube_pose(data)
    info["rng"], key1, key2, key3 = jax.random.split(info["rng"], 4)
    rand_quat = amazing_hand_base.uniform_quat(key1)
    rand_pos = jax.random.uniform(key2, (3,), minval=-0.5, maxval=0.5)
    rand_pose = jp.concatenate([rand_pos, rand_quat])
    m = self._config.obs_noise.level * jax.random.bernoulli(
        key3, self._config.obs_noise.random_ori_injection_prob
    )
    noisy_pose = noisy_pose * (1 - m) + rand_pose * m

    palm_pos = self.get_palm_position(data)
    cube_pos_error = palm_pos - noisy_pose[:3]
    cube_pos_error_history = (
        jp.roll(info["cube_pos_error_history"], 3).at[:3].set(cube_pos_error)
    )
    info["cube_pos_error_history"] = cube_pos_error_history

    goal_quat = self.get_cube_goal_orientation(data)
    quat_diff = math.quat_mul(noisy_pose[3:], math.quat_inv(goal_quat))
    xmat_diff = math.quat_to_mat(quat_diff).ravel()[3:]
    cube_ori_error_history = (
        jp.roll(info["cube_ori_error_history"], 6).at[:6].set(xmat_diff)
    )
    info["cube_ori_error_history"] = cube_ori_error_history

    cube_pos_error_uncorrupted = palm_pos - self.get_cube_position(data)
    cube_quat_uncorrupted = self.get_cube_orientation(data)
    quat_diff_uncorrupted = math.quat_mul(
        cube_quat_uncorrupted, math.quat_inv(goal_quat)
    )
    xmat_diff_uncorrupted = math.quat_to_mat(quat_diff_uncorrupted).ravel()[3:]

    state = jp.concatenate([
        noisy_joint_angles,       # 8
        qpos_error_history,       # 8 * history_len
        cube_pos_error_history,   # 3 * history_len
        cube_ori_error_history,   # 6 * history_len
        info["last_act"],         # 8
    ])

    privileged_state = jp.concatenate([
        state,
        data.qpos[self._hand_qids],
        data.qvel[self._hand_dqids],
        self.get_fingertip_positions(data),
        cube_pos_error_uncorrupted,
        xmat_diff_uncorrupted,
        self.get_cube_linvel(data),
        self.get_cube_angvel(data),
        info["pert_dir"],
        data.xfrc_applied[self._cube_body_id],
    ])

    return {
        "state": state,
        "privileged_state": privileged_state,
    }

  def _get_reward(
      self,
      data: mjx.Data,
      action: jax.Array,
      info: dict[str, Any],
      metrics: dict[str, Any],
      done: jax.Array,
      prev_ori_error: jax.Array,
  ) -> dict[str, jax.Array]:
    del done, metrics

    cube_pos = self.get_cube_position(data)
    palm_pos = self.get_palm_position(data)
    cube_pose_mse = jp.linalg.norm(palm_pos - cube_pos)
    cube_pos_reward = reward.tolerance(
        cube_pose_mse, (0, 0.02), margin=0.05, sigmoid="linear"
    )

    terminated = self._get_termination(data, info)
    hand_pose_reward = jp.sum(
        jp.square(data.qpos[self._hand_qids] - self._default_pose)
    )

    ori_error = self._cube_orientation_error(data)
    ori_progress = jp.clip((prev_ori_error - ori_error) / self.dt, -6.0, 6.0)
    angvel_norm = jp.linalg.norm(self.get_cube_angvel(data))
    stagnation = ((ori_error > 0.25) & (angvel_norm < 0.25)).astype(float)

    return {
        "orientation": reward.tolerance(
            ori_error, (0, 0.2), margin=jp.pi, sigmoid="linear"
        ),
        "ori_progress": ori_progress,
        "position": cube_pos_reward,
        "termination": terminated,
        "hand_pose": hand_pose_reward,
        "action_rate": self._cost_action_rate(
            action, info["last_act"], info["last_last_act"]
        ),
        "joint_vel": self._cost_joint_vel(data),
        "energy": self._cost_energy(
            data.qvel[self._hand_dqids], data.actuator_force
        ),
        "stagnation": stagnation,
    }

  def _cost_energy(
      self, qvel: jax.Array, qfrc_actuator: jax.Array
  ) -> jax.Array:
    return jp.sum(jp.abs(qvel) * jp.abs(qfrc_actuator))

  def _cube_orientation_error(self, data: mjx.Data) -> jax.Array:
    cube_ori = self.get_cube_orientation(data)
    cube_goal_ori = self.get_cube_goal_orientation(data)
    quat_diff = math.quat_mul(cube_ori, math.quat_inv(cube_goal_ori))
    quat_diff = math.normalize(quat_diff)
    return 2.0 * jp.asin(jp.clip(math.norm(quat_diff[1:]), max=1.0))

  def _cost_action_rate(
      self, act: jax.Array, last_act: jax.Array, last_last_act: jax.Array
  ) -> jax.Array:
    c1 = jp.sum(jp.square(act - last_act))
    c2 = jp.sum(jp.square(act - 2 * last_act + last_last_act))
    return c1 + c2

  def _cost_joint_vel(self, data: mjx.Data) -> jax.Array:
    max_velocity = 5.0
    vel_tolerance = 1.0
    hand_qvel = data.qvel[self._hand_dqids]
    return jp.sum((hand_qvel / (max_velocity - vel_tolerance)) ** 2)

  def _maybe_apply_perturbation(
      self, state: mjx_env.State, rng: jax.Array
  ) -> mjx_env.State:
    def gen_dir(rng: jax.Array) -> jax.Array:
      direction = jax.random.normal(rng, (6,))
      return direction / jp.linalg.norm(direction)

    def get_xfrc(
        state: mjx_env.State, pert_dir: jax.Array, i: jax.Array
    ) -> jax.Array:
      u_t = 0.5 * jp.sin(jp.pi * i / state.info["pert_duration_steps"])
      force = (
          u_t
          * self._cube_mass
          * state.info["pert_vel"]
          / (state.info["pert_duration_steps"] * self.dt)
      )
      xfrc_applied = jp.zeros((self.mjx_model.nbody, 6))
      xfrc_applied = xfrc_applied.at[self._cube_body_id].set(force * pert_dir)
      return xfrc_applied

    step, last_pert_step = state.info["step"], state.info["last_pert_step"]
    start_pert = jp.mod(step, state.info["pert_wait_steps"]) == 0
    start_pert &= step != 0
    last_pert_step = jp.where(start_pert, step, last_pert_step)
    duration = jp.clip(step - last_pert_step, 0, 100_000)
    in_pert_interval = duration < state.info["pert_duration_steps"]

    pert_dir = jp.where(start_pert, gen_dir(rng), state.info["pert_dir"])
    xfrc = get_xfrc(state, pert_dir, duration) * in_pert_interval

    state.info["pert_dir"] = pert_dir
    state.info["last_pert_step"] = last_pert_step
    data = state.data.replace(xfrc_applied=xfrc)
    return state.replace(data=data)


def domain_randomize(model: mjx.Model, rng: jax.Array):
  mj_model = CubeReorient().mj_model
  if model.ngeom != mj_model.ngeom:
    mj_model = CubeReorient(config_overrides={"roll90.enabled": True}).mj_model
  cube_body_id = mj_model.body("cube").id
  hand_qids = mjx_env.get_qpos_ids(mj_model, consts.JOINT_NAMES)
  hand_dqids = mjx_env.get_qvel_ids(mj_model, consts.JOINT_NAMES)
  hand_body_ids = np.array([mj_model.body(n).id for n in consts.SHELL_BODY_NAMES])
  fingertip_geom_ids = [mj_model.geom(g).id for g in consts.FINGERTIP_NAMES]

  @jax.vmap
  def rand(rng):
    rng, key = jax.random.split(rng)
    fingertip_friction = jax.random.uniform(key, (1,), minval=0.5, maxval=1.0)
    geom_friction = model.geom_friction.at[fingertip_geom_ids, 0].set(
        fingertip_friction
    )

    rng, key1, key2 = jax.random.split(rng, 3)
    dmass = jax.random.uniform(key1, minval=0.8, maxval=1.2)
    body_inertia = model.body_inertia.at[cube_body_id].set(
        model.body_inertia[cube_body_id] * dmass
    )
    dpos = jax.random.uniform(key2, (3,), minval=-5e-3, maxval=5e-3)
    body_ipos = model.body_ipos.at[cube_body_id].set(
        model.body_ipos[cube_body_id] + dpos
    )

    rng, key = jax.random.split(rng)
    qpos0 = model.qpos0.at[hand_qids].set(
        model.qpos0[hand_qids]
        + jax.random.uniform(key, shape=(consts.NU,), minval=-0.05, maxval=0.05)
    )

    rng, key = jax.random.split(rng)
    frictionloss = model.dof_frictionloss[hand_dqids] * jax.random.uniform(
        key, shape=(consts.NU,), minval=0.5, maxval=2.0
    )
    dof_frictionloss = model.dof_frictionloss.at[hand_dqids].set(frictionloss)

    rng, key = jax.random.split(rng)
    armature = model.dof_armature[hand_dqids] * jax.random.uniform(
        key, shape=(consts.NU,), minval=1.0, maxval=1.05
    )
    dof_armature = model.dof_armature.at[hand_dqids].set(armature)

    rng, key = jax.random.split(rng)
    dmass_links = jax.random.uniform(
        key, shape=(len(hand_body_ids),), minval=0.9, maxval=1.1
    )
    body_mass = model.body_mass.at[hand_body_ids].set(
        model.body_mass[hand_body_ids] * dmass_links
    )

    rng, key = jax.random.split(rng)
    kp = model.actuator_gainprm[:, 0] * jax.random.uniform(
        key, (model.nu,), minval=0.8, maxval=1.2
    )
    actuator_gainprm = model.actuator_gainprm.at[:, 0].set(kp)
    actuator_biasprm = model.actuator_biasprm.at[:, 1].set(-kp)

    rng, key = jax.random.split(rng)
    kd = model.dof_damping[hand_dqids] * jax.random.uniform(
        key, (consts.NU,), minval=0.8, maxval=1.2
    )
    dof_damping = model.dof_damping.at[hand_dqids].set(kd)

    return (
        geom_friction,
        body_mass,
        body_inertia,
        body_ipos,
        qpos0,
        dof_frictionloss,
        dof_armature,
        dof_damping,
        actuator_gainprm,
        actuator_biasprm,
    )

  (
      geom_friction,
      body_mass,
      body_inertia,
      body_ipos,
      qpos0,
      dof_frictionloss,
      dof_armature,
      dof_damping,
      actuator_gainprm,
      actuator_biasprm,
  ) = rand(rng)

  in_axes = jax.tree_util.tree_map(lambda x: None, model)
  in_axes = in_axes.tree_replace({
      "geom_friction": 0,
      "body_mass": 0,
      "body_inertia": 0,
      "body_ipos": 0,
      "qpos0": 0,
      "dof_frictionloss": 0,
      "dof_armature": 0,
      "dof_damping": 0,
      "actuator_gainprm": 0,
      "actuator_biasprm": 0,
  })

  model = model.tree_replace({
      "geom_friction": geom_friction,
      "body_mass": body_mass,
      "body_inertia": body_inertia,
      "body_ipos": body_ipos,
      "qpos0": qpos0,
      "dof_frictionloss": dof_frictionloss,
      "dof_armature": dof_armature,
      "dof_damping": dof_damping,
      "actuator_gainprm": actuator_gainprm,
      "actuator_biasprm": actuator_biasprm,
  })

  return model, in_axes


def roll90_real_config() -> config_dict.ConfigDict:
  cfg = default_config()
  cfg.roll90.enabled = True
  cfg.episode_length = 200          # 10s per single +90 deg +X roll
  cfg.detent_min = 0.005
  cfg.detent_max = 0.007
  cfg.settle_twist_rad = 0.21       # ~12 deg clean-hinge gate for +100 success
  cfg.wrist_x_min = 0.084
  cfg.reward_config.scales.slice_twist = -18.0   # quadratic: strong at 90 deg, tiny at <10 deg
  cfg.reward_config.scales.wrist_guard = -40.0
  return cfg


class CubeRoll90Real(CubeReorient):
  """Warm-startable +90 deg +X roll on unlocked magnetic GAN i4 Leap (matches 67/122 reorient obs)."""

  @property
  def _roll90_enabled(self) -> bool:
    return True

  def _load_mj_model(self, xml_path: str) -> mujoco.MjModel:
    # Keep the same finger collision geometry as the continuous solver.
    return amazing_hand_base.AmazingHandEnv._load_mj_model(self, xml_path)

  def __init__(
      self,
      config: config_dict.ConfigDict = roll90_real_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    xml_path = (consts.ROOT_PATH / "xmls" / "scene_mjx_rubiks_U.xml").as_posix()
    super().__init__(
        xml_path=xml_path, config=config, config_overrides=config_overrides
    )

    # Match realistic unlocked-hinge physics: unified 0.35 friction + 0.001 frictionloss
    for gname in ("cube", "cube_layer_geom"):
      gid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_GEOM, gname)
      if gid >= 0:
        self._mj_model.geom_friction[gid, :2] = (0.35, 0.05)
    hinge_jid = self._mj_model.joint("layer_hinge").id
    self._layer_qpos_adr = int(self._mj_model.jnt_qposadr[hinge_jid])
    self._layer_dof_adr = int(self._mj_model.jnt_dofadr[hinge_jid])
    self._mj_model.dof_frictionloss[self._layer_dof_adr] = 0.001
    self._mj_model.opt.iterations = 20
    self._mj_model.opt.ls_iterations = 20
    self._mjx_model = mjx_env.put_model(self._mj_model, impl=self._config.impl)

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, rng_det = jax.random.split(rng)
    state = super().reset(rng)
    detent_k = jax.random.uniform(
        rng_det, (), minval=float(self._config.detent_min), maxval=float(self._config.detent_max)
    )
    info = {**state.info, "detent_k": detent_k}
    metrics = {**state.metrics, "layer_twist_deg": jp.zeros(())}
    return state.replace(info=info, metrics=metrics)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    if self._config.pert_config.enable:
      state = self._maybe_apply_perturbation(state, state.info["rng"])

    delta = action * self._config.action_scale
    motor_targets = state.data.ctrl + delta
    motor_targets = jp.clip(motor_targets, self._lowers, self._uppers)
    motor_targets = (
        self._config.ema_alpha * motor_targets
        + (1 - self._config.ema_alpha) * state.info["motor_targets"]
    )

    prev_ori_error = self._cube_orientation_error(state.data)
    detent_k = state.info["detent_k"]

    def substep(d, _):
      th = d.qpos[self._layer_qpos_adr]
      tau = -detent_k * (0.75 * jp.sin(4.0 * th) + 0.25 * jp.sin(8.0 * th))
      d = d.replace(qfrc_applied=d.qfrc_applied.at[self._layer_dof_adr].set(tau))
      d = mjx_env.step(self.mjx_model, d, motor_targets, 1)
      return d, None

    data, _ = jax.lax.scan(substep, state.data, None, length=self.n_substeps)
    state.info["motor_targets"] = motor_targets

    ori_error = self._cube_orientation_error(data)
    twist = jp.abs(data.qpos[self._layer_qpos_adr])
    done = self._get_termination(data, state.info)

    speed = jp.linalg.norm(self.get_cube_angvel(data))
    cube_pos = self.get_cube_position(data)
    settled = (
        (ori_error <= 0.35)
        & (speed <= 2.2)
        & (twist <= float(self._config.settle_twist_rad))
        & (cube_pos[0] >= float(self._config.wrist_x_min) - 0.002)
        & ~done
    )
    state.info["settle_steps"] = jp.where(
        settled, state.info["settle_steps"] + 1, 0
    )
    success = state.info["settle_steps"] == 2
    state.metrics["dropped"] = done.astype(float)
    state.metrics["layer_twist_deg"] = twist * (180.0 / 3.14159265)

    state.info["steps_since_last_success"] = jp.where(
        success, 0, state.info["steps_since_last_success"] + 1
    )
    state.info["success_count"] = jp.where(
        success, state.info["success_count"] + 1, state.info["success_count"]
    )
    state.metrics["steps_since_last_success"] = state.info["steps_since_last_success"]
    state.metrics["success_count"] = state.info["success_count"]

    obs = self._get_obs(data, state.info)

    rewards = self._get_reward(data, action, state.info, state.metrics, done, prev_ori_error)
    rewards["slice_twist"] = jp.square(twist)
    rewards["wrist_guard"] = jp.maximum(float(self._config.wrist_x_min) - cube_pos[0], 0.0)
    rewards = {
        k: v * self._config.reward_config.scales[k] for k, v in rewards.items()
    }
    reward_val = sum(rewards.values()) * self.dt
    done = done | success

    state.metrics["reward/success"] = success.astype(float)
    reward_val += success * self._config.reward_config.success_reward

    state.info["step"] += 1
    state.info["last_last_act"] = state.info["last_act"]
    state.info["last_act"] = action
    for k, v in rewards.items():
      state.metrics[f"reward/{k}"] = v

    done = done.astype(reward_val.dtype)
    return state.replace(data=data, obs=obs, reward=reward_val, done=done)


def domain_randomize_real(model: mjx.Model, rng: jax.Array):
  """Randomize the split cube and hand used by Roll90Real."""
  mj_model = CubeRoll90Real(config_overrides={"impl": model.impl.value}).mj_model
  cube_bodies = np.array([mj_model.body(n).id for n in ("cube", "cube_layer")])
  cube_geoms = np.array([mj_model.geom(n).id for n in ("cube", "cube_layer_geom")])
  tips = np.array([mj_model.geom(n).id for n in consts.FINGERTIP_NAMES])
  hand_dofs = mjx_env.get_qvel_ids(mj_model, consts.JOINT_NAMES)
  hinge_dof = int(mj_model.jnt_dofadr[mj_model.joint("layer_hinge").id])

  @jax.vmap
  def randomize(key):
    mass, cube_friction, tip_friction, hinge_damping, hinge_loss, kp, kd = (
        jax.random.split(key, 7)
    )
    mass_scale = jax.random.uniform(mass, (), minval=0.85, maxval=1.15)
    slide_friction = jax.random.uniform(cube_friction, (), minval=0.25, maxval=0.45)
    tip_scale = jax.random.uniform(tip_friction, (len(tips),), minval=0.85, maxval=1.15)
    geom_friction = model.geom_friction.at[cube_geoms, 0].set(slide_friction)
    geom_friction = geom_friction.at[tips, 0].multiply(tip_scale)

    hinge_scale = jax.random.uniform(hinge_damping, (), minval=0.8, maxval=1.2)
    friction_loss = jax.random.uniform(hinge_loss, (), minval=0.0005, maxval=0.0015)
    kp_scale = jax.random.uniform(kp, (model.nu,), minval=0.85, maxval=1.15)
    kd_scale = jax.random.uniform(kd, (model.nu,), minval=0.85, maxval=1.15)
    damping = model.dof_damping.at[hinge_dof].multiply(hinge_scale)
    damping = damping.at[hand_dofs].multiply(kd_scale)
    bias = model.actuator_biasprm.at[:, 1].multiply(kp_scale)
    bias = bias.at[:, 2].multiply(kd_scale)
    return {
        "body_mass": model.body_mass.at[cube_bodies].multiply(mass_scale),
        "body_inertia": model.body_inertia.at[cube_bodies].multiply(mass_scale),
        "geom_friction": geom_friction,
        "dof_damping": damping,
        "dof_frictionloss": model.dof_frictionloss.at[hinge_dof].set(friction_loss),
        "actuator_gainprm": model.actuator_gainprm.at[:, 0].multiply(kp_scale),
        "actuator_biasprm": bias,
    }

  fields = randomize(rng)
  in_axes = jax.tree.map(lambda _: None, model).tree_replace(dict.fromkeys(fields, 0))
  return model.tree_replace(fields), in_axes


def roll90_zerocam_config() -> config_dict.ConfigDict:
  """Config for zero-camera 54-dim Roll90Real with 10 Hz BLE gyro and encoder noise."""
  cfg = roll90_real_config()
  cfg.phase4 = True
  cfg.reward_config.scales.slice_twist = -22.0
  cfg.reward_config.scales.y_guard = -25.0
  cfg.settle_y_min = -0.0005
  cfg.settle_y_max = 0.0045
  cfg.settle_z_max = 0.0335
  cfg.settle_ori_rad = 0.22
  cfg.settle_twist_rad = 0.08
  cfg.max_layer_twist_deg = 28.0
  cfg.obs_noise.scales.joint_pos = 0.035
  cfg.detent_min, cfg.detent_max = hardware.DETENT_NM
  cfg.reset_x_range = [0.078, 0.098]
  cfg.reset_y_range = [-0.012, 0.014]
  cfg.reset_z_range = [0.045, 0.053]
  cfg.reset_ctrl_noise = 0.03
  cfg.spawn_table = "roll90_reset_bank.npz"
  cfg.max_action_delay = 2
  cfg.rolls_per_episode = 1
  cfg.hard_physics_prob = 0.0
  return cfg


class CubeRoll90ZeroCam(CubeRoll90Real):
  """Zero-camera +90 deg +X roll on unlocked GAN i4 Leap (54-dim Actor, 182-dim Critic)."""

  def __init__(
      self,
      config: config_dict.ConfigDict = roll90_zerocam_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    super().__init__(config=config, config_overrides=config_overrides)
    self._cube_center_sid = self._mj_model.site("cube_center").id
    cube_jid = self._mj_model.joint("cube_freejoint").id
    self._cube_dof_adr = int(self._mj_model.jnt_dofadr[cube_jid])
    spawn_table_name = self._config.get("spawn_table", "")
    self._spawn_table = None
    self._reset_bank = None
    self._composed_reset = None
    if spawn_table_name:
      table_path = Path(__file__).parent / spawn_table_name
      if table_path.suffix == ".npz":
        with np.load(table_path) as bank:
          self._reset_bank = tuple(jp.asarray(bank[name], dtype=jp.float32)
                                   for name in ("qpos68", "ctrl8", "pos3"))
          if "cube_quat" in bank:
            self._composed_reset = tuple(jp.asarray(bank[name], dtype=jp.float32)
                                         for name in ("cube_quat", "hinge", "qvel"))
      else:
        self._spawn_table = jp.asarray(np.load(table_path), dtype=jp.float32)
    hardware.configure_nominal(self._mj_model)
    self._mjx_model = mjx_env.put_model(self._mj_model, impl=self._config.impl)

  def _zerocam_obs(
      self,
      data: mjx.Data,
      info: dict[str, Any],
      teacher_obs: dict[str, jax.Array],
  ) -> dict[str, jax.Array]:
    goal_quat = self.get_cube_goal_orientation(data)
    q_diff = math.normalize(math.quat_mul(info["gyro_quat"], math.quat_inv(goal_quat)))
    relative_ori = math.quat_to_mat(q_diff).ravel()[3:]
    state_54 = jp.concatenate([info["qpos_hist"], info["act_hist"], relative_ori])
    cube_pos = self.get_cube_position(data)
    priv_182 = jp.concatenate([
        teacher_obs["privileged_state"],
        cube_pos,
        jp.array([
            data.qpos[self._layer_qpos_adr],
            data.qvel[self._layer_dof_adr],
            info["detent_k"],
        ]),
        state_54,
    ])
    return {"state": state_54, "privileged_state": priv_182}

  def reset(self, rng: jax.Array) -> mjx_env.State:
    (
        rng,
        ctrl_rng,
        px_rng,
        py_rng,
        pz_rng,
        ax_rng,
        ang_rng,
        u_rng,
        det_rng,
        hardware_rng,
        q_rng,
        pert1,
        pert2,
        pert3,
    ) = jax.random.split(rng, 14)

    goal_quat = math.axis_angle_to_quat(jp.array([1.0, 0.0, 0.0]), jp.pi / 2.0)
    axis = math.normalize(jax.random.normal(ax_rng, (3,)))
    angle = jax.random.uniform(ang_rng, (), minval=-0.12, maxval=0.12)
    start_quat = math.axis_angle_to_quat(axis, angle)
    qvel = jp.zeros(self.mjx_model.nv)

    if self._reset_bank is not None:
      bank_q68, bank_c8, bank_p3 = self._reset_bank
      idx = jax.random.randint(px_rng, (), 0, bank_p3.shape[0])
      init_ctrl = bank_c8[idx]
      xy_jitter = jax.random.uniform(py_rng, (2,), minval=-0.0002, maxval=0.0002)
      start_pos = bank_p3[idx].at[:2].add(xy_jitter)
      u_init = jax.random.uniform(u_rng, (), minval=-0.02, maxval=0.02)
      if self._composed_reset is not None:
        bank_quat, bank_hinge, bank_vel = self._composed_reset
        start_quat, u_init, qvel = bank_quat[idx], bank_hinge[idx], bank_vel[idx]
      qpos = (
          self._init_q.at[:68]
          .set(bank_q68[idx])
          .at[self._cube_qids]
          .set(jp.concatenate([start_pos, start_quat]))
          .at[self._layer_qpos_adr]
          .set(u_init)
      )
    else:
      ctrl_noise = float(self._config.get("reset_ctrl_noise", 0.03))
      init_ctrl = jp.clip(
          self._init_ctrl + ctrl_noise * jax.random.normal(ctrl_rng, (consts.NU,)),
          self._lowers,
          self._uppers,
      )
      if self._spawn_table is not None:
        idx = jax.random.randint(px_rng, (), 0, self._spawn_table.shape[0])
        start_pos = self._spawn_table[idx] + jax.random.uniform(
            py_rng, (3,), minval=-0.0003, maxval=0.0003
        )
      else:
        rx = jax.random.uniform(
            px_rng,
            (),
            minval=float(self._config.reset_x_range[0]),
            maxval=float(self._config.reset_x_range[1]),
        )
        ry = jax.random.uniform(
            py_rng,
            (),
            minval=float(self._config.reset_y_range[0]),
            maxval=float(self._config.reset_y_range[1]),
        )
        rz = jax.random.uniform(
            pz_rng,
            (),
            minval=float(self._config.reset_z_range[0]),
            maxval=float(self._config.reset_z_range[1]),
        )
        rz = jp.where(ry < -0.004, jp.maximum(rz, 0.051), rz)
        start_pos = jp.array([rx, ry, rz])
      qpos = self._init_q.at[self._hand_qids].set(init_ctrl)
      qpos = qpos.at[self._cube_qids].set(jp.concatenate([start_pos, start_quat]))
      u_init = jax.random.uniform(u_rng, (), minval=-0.04, maxval=0.04)
      qpos = qpos.at[self._layer_qpos_adr].set(u_init)
    data = mjx_env.make_data(
        self._mj_model,
        qpos=qpos,
        ctrl=init_ctrl,
        qvel=qvel,
        mocap_pos=self._init_mpos,
        mocap_quat=goal_quat,
        impl=self._mjx_model.impl.value,
        naconmax=self._config.naconmax,
        njmax=self._config.njmax,
    )
    indices = self._reset_pose_sensors
    sensors = self._home_sensors.at[indices["cube_position"]].set(start_pos)
    sensors = sensors.at[indices["cube_orientation"]].set(start_quat)
    sensors = sensors.at[indices["cube_goal_orientation"]].set(goal_quat)
    data = data.replace(sensordata=sensors)

    pert_wait_steps = jax.random.randint(
        pert1,
        (1,),
        minval=self._config.pert_config.pert_wait_steps[0],
        maxval=self._config.pert_config.pert_wait_steps[1],
    )
    pert_duration_steps = jax.random.randint(
        pert2,
        (1,),
        minval=self._config.pert_config.pert_duration_steps[0],
        maxval=self._config.pert_config.pert_duration_steps[1],
    )
    pert_lin = jax.random.uniform(
        pert3,
        minval=self._config.pert_config.linear_velocity_pert[0],
        maxval=self._config.pert_config.linear_velocity_pert[1],
    )
    pert_ang = jax.random.uniform(
        pert3,
        minval=self._config.pert_config.angular_velocity_pert[0],
        maxval=self._config.pert_config.angular_velocity_pert[1],
    )
    pert_velocity = jp.array([pert_lin] * 3 + [pert_ang] * 3)

    det_rng, hp_rng, det_hard_rng = jax.random.split(det_rng, 3)
    detent_uniform = jax.random.uniform(
        det_rng,
        (),
        minval=float(self._config.detent_min),
        maxval=float(self._config.detent_max),
    )
    detent_hard = jax.random.uniform(det_hard_rng, (), minval=0.003, maxval=0.0055)
    use_hard = jax.random.bernoulli(hp_rng, float(self._config.get("hard_physics_prob", 0.0)))
    detent_k = jp.where(use_hard, detent_hard, detent_uniform)
    hand_q = data.qpos[self._hand_qids]
    noisy_q0 = hardware.noisy_joints(q_rng, hand_q)
    h_len = int(self._config.history_len)

    info: dict[str, Any] = {
        "rng": rng,
        "step": jp.array(0, dtype=jp.int32),
        "steps_since_last_success": jp.array(0, dtype=jp.int32),
        "success_count": jp.array(0, dtype=jp.int32),
        "last_act": jp.zeros(self.mjx_model.nu),
        "last_last_act": jp.zeros(self.mjx_model.nu),
        "motor_targets": data.ctrl,
        "qpos_error_history": jp.zeros(h_len * consts.NU),
        "cube_pos_error_history": jp.zeros(h_len * 3),
        "cube_ori_error_history": jp.zeros(h_len * 6),
        "goal_quat_dquat": jp.zeros(3),
        "pert_wait_steps": pert_wait_steps,
        "pert_duration_steps": pert_duration_steps,
        "pert_vel": pert_velocity,
        "pert_dir": jp.zeros(6, dtype=float),
        "last_pert_step": jp.array([-jp.inf], dtype=float),
        "settle_steps": jp.array(0, dtype=jp.int32),
        "rolls_done": jp.array(0, dtype=jp.int32),
        "detent_k": detent_k,
        **hardware.reset_info(
            hardware_rng,
            data.ctrl,
            self.get_cube_orientation(data),
            max_delay=int(self._config.get("max_action_delay", 2)),
        ),
        "peak_twist": jp.abs(u_init),
        "qpos_hist": jp.tile(noisy_q0, h_len),
        "act_hist": jp.zeros(h_len * consts.NU),
    }

    teacher_obs = CubeRoll90Real._get_obs(self, data, info)
    info["teacher_state"] = teacher_obs["state"]
    obs = self._zerocam_obs(data, info, teacher_obs)

    metrics = {
        f"reward/{k}": jp.zeros((), dtype=jp.float32)
        for k in self._config.reward_config.scales.keys()
    }
    metrics["reward/success"] = jp.zeros((), dtype=jp.float32)
    metrics["steps_since_last_success"] = jp.zeros((), dtype=jp.float32)
    metrics["success_count"] = jp.zeros((), dtype=jp.float32)
    metrics["dropped"] = jp.zeros((), dtype=jp.float32)
    metrics["layer_twist_deg"] = jp.zeros((), dtype=jp.float32)
    metrics["peak_layer_twist_deg"] = jp.zeros((), dtype=jp.float32)
    metrics["layer_slip"] = jp.zeros((), dtype=jp.float32)
    return mjx_env.State(data, obs, jp.zeros((), dtype=jp.float32), jp.zeros((), dtype=jp.float32), metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    info = dict(state.info)
    if self._config.pert_config.enable:
      state = self._maybe_apply_perturbation(state, info["rng"])
      info["pert_dir"] = state.info["pert_dir"]
      info["last_pert_step"] = state.info["last_pert_step"]

    delta = action * self._config.action_scale
    motor_targets = info["motor_targets"] + delta
    motor_targets = jp.clip(motor_targets, self._lowers, self._uppers)
    motor_targets = (
        self._config.ema_alpha * motor_targets
        + (1.0 - self._config.ema_alpha) * info["motor_targets"]
    )

    servo_target, info["target_buffer"] = hardware.dequeue(
        info, motor_targets, state.data.ctrl, self.dt
    )
    prev_ori_error = self._cube_orientation_error(state.data)
    detent_k = info["detent_k"]

    def substep(d, _):
      th = d.qpos[self._layer_qpos_adr]
      tau = -detent_k * (0.75 * jp.sin(4.0 * th) + 0.25 * jp.sin(8.0 * th))
      d = d.replace(qfrc_applied=d.qfrc_applied.at[self._layer_dof_adr].set(tau))
      d = mjx_env.step(self.mjx_model, d, servo_target, 1)
      return d, jp.abs(d.qpos[self._layer_qpos_adr])

    data, twist_samples = jax.lax.scan(substep, state.data, None, length=self.n_substeps)
    info["motor_targets"] = motor_targets

    ori_error = self._cube_orientation_error(data)
    twist = jp.abs(data.qpos[self._layer_qpos_adr])
    step_peak = jp.max(twist_samples)
    info["peak_twist"] = jp.maximum(info["peak_twist"], step_peak)
    dropped = self._get_termination(data, info)
    slipped = info["peak_twist"] >= jp.deg2rad(self._config.max_layer_twist_deg)
    done = dropped | slipped

    speed = jp.linalg.norm(self.get_cube_angvel(data))
    cube_center = data.site_xpos[self._cube_center_sid]
    settled = (
        (ori_error <= float(self._config.settle_ori_rad))
        & (speed <= 2.0)
        & (twist <= float(self._config.settle_twist_rad))
        & (cube_center[0] >= float(self._config.wrist_x_min) - 0.001)
        & (cube_center[1] >= float(self._config.settle_y_min))
        & (cube_center[1] <= float(self._config.settle_y_max))
        & (cube_center[2] <= float(self._config.settle_z_max))
        & ~done
    )
    info["settle_steps"] = jp.where(settled, info["settle_steps"] + 1, jp.array(0, dtype=jp.int32))
    success = info["settle_steps"] == 2
    rolls_per_ep = int(self._config.get("rolls_per_episode", 1))
    rolls_done = jp.where(success, info["rolls_done"] + 1, info["rolls_done"])
    info["rolls_done"] = rolls_done
    episode_success = success & (rolls_done >= rolls_per_ep)
    chain_advance = success & ~episode_success

    info["steps_since_last_success"] = jp.where(
        success, jp.array(0, dtype=jp.int32), info["steps_since_last_success"] + 1
    )
    info["success_count"] = jp.where(
        success, info["success_count"] + 1, info["success_count"]
    )

    # Compute 67-dim teacher observation BEFORE updating last_act (exact parity with CubeRoll90Real).
    teacher_obs = CubeRoll90Real._get_obs(self, data, info)
    info["teacher_state"] = teacher_obs["state"]

    rewards = self._get_reward(data, action, info, state.metrics, done, prev_ori_error)
    rewards["slice_twist"] = jp.square(step_peak)
    rewards["wrist_guard"] = jp.maximum(float(self._config.wrist_x_min) - cube_center[0], 0.0)
    rewards["y_guard"] = jp.maximum(jp.abs(cube_center[1] - 0.002) - 0.0015, 0.0)
    rewards = {
        k: (v * self._config.reward_config.scales[k]).astype(jp.float32)
        for k, v in rewards.items()
    }
    reward_val = (sum(rewards.values()) * self.dt).astype(jp.float32)
    reward_val = (reward_val + success.astype(jp.float32) * float(self._config.reward_config.success_reward)).astype(jp.float32)
    done = (done | episode_success).astype(jp.float32)

    step_num = info["step"] + 1
    info["step"] = step_num
    info["last_last_act"] = info["last_act"]
    info["last_act"] = action

    # Update 54-dim zero-camera observation histories AFTER step & action (matches FlipYawReal & solve_sim.py).
    info["rng"], q_rng, gyro_rng = jax.random.split(info["rng"], 3)
    noisy_q = hardware.noisy_joints(q_rng, data.qpos[self._hand_qids])
    info["qpos_hist"] = jp.concatenate([noisy_q, info["qpos_hist"][:-consts.NU]])
    info["act_hist"] = jp.concatenate([action, info["act_hist"][:-consts.NU]])
    info["gyro_quat"] = hardware.update_gyro(
        gyro_rng, info, self.get_cube_orientation(data), step_num, self.dt
    )

    if rolls_per_ep > 1:
      goal_quat = self.get_cube_goal_orientation(data)
      q_cur = data.qpos[self._cube_qids[3:7]]
      q_resid = math.normalize(math.quat_mul(q_cur, math.quat_inv(goal_quat)))
      w_cur = data.qvel[self._cube_dof_adr + 3 : self._cube_dof_adr + 6]
      w_new = math.rotate(w_cur, goal_quat)
      data = data.replace(
          qpos=jp.where(chain_advance, data.qpos.at[self._cube_qids[3:7]].set(q_resid), data.qpos),
          qvel=jp.where(
              chain_advance,
              data.qvel.at[self._cube_dof_adr + 3 : self._cube_dof_adr + 6].set(w_new),
              data.qvel,
          ),
      )
      info["gyro_quat"] = jp.where(
          chain_advance,
          math.normalize(math.quat_mul(info["gyro_quat"], math.quat_inv(goal_quat))),
          info["gyro_quat"],
      )
      info["settle_steps"] = jp.where(chain_advance, jp.array(0, dtype=jp.int32), info["settle_steps"])
      info["peak_twist"] = jp.where(chain_advance, twist, info["peak_twist"])
      info["act_hist"] = jp.where(chain_advance, jp.zeros_like(info["act_hist"]), info["act_hist"])
      info["qpos_hist"] = jp.where(
          chain_advance, jp.tile(noisy_q, int(self._config.history_len)), info["qpos_hist"]
      )

    obs = self._zerocam_obs(data, info, teacher_obs)

    metrics = dict(state.metrics)
    metrics["dropped"] = dropped.astype(jp.float32)
    metrics["layer_slip"] = slipped.astype(jp.float32)
    metrics["peak_layer_twist_deg"] = jp.rad2deg(info["peak_twist"]).astype(jp.float32)
    metrics["layer_twist_deg"] = (twist * (180.0 / 3.14159265)).astype(jp.float32)
    metrics["steps_since_last_success"] = info["steps_since_last_success"].astype(jp.float32)
    metrics["success_count"] = info["success_count"].astype(jp.float32)
    metrics["reward/success"] = success.astype(jp.float32)
    for k, v in rewards.items():
      metrics[f"reward/{k}"] = v

    return state.replace(
        data=data, obs=obs, reward=reward_val, done=done, metrics=metrics, info=info
    )



def domain_randomize_zerocam(model: mjx.Model, rng: jax.Array):
  scene = CubeRoll90ZeroCam(config_overrides={"impl": model.impl.value}).mj_model
  rand_model, axes = hardware.randomize_model(model, rng, scene)
  hard_prob = float(os.environ.get("ROLL_HARD_PHYSICS_PROB", "0.0"))
  if hard_prob > 0.0:
    cube_geoms = hardware.model_ids(scene).cube_geoms

    @jax.vmap
    def bias_friction(key, geom_fric):
      k1, k2 = jax.random.split(key)
      use_hard = jax.random.bernoulli(k1, hard_prob)
      hard_fric = jax.random.uniform(k2, (), minval=0.42, maxval=0.55)
      return jp.where(use_hard, geom_fric.at[cube_geoms, 0].set(hard_fric), geom_fric)

    rand_model = rand_model.tree_replace(
        {"geom_friction": bias_friction(rng, rand_model.geom_friction)}
    )
  return rand_model, axes
