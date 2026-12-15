"""Zero-camera 90-deg clockwise roll reorientation with off-palm 4-finger cradle."""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math

from mujoco_playground._src import mjx_env
from mujoco_playground._src.manipulation.amazing_hand import amazing_hand_constants as consts
from mujoco_playground._src.manipulation.amazing_hand import base as amazing_hand_base


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.05,
      sim_dt=0.005,
      action_scale=0.45,
      action_repeat=1,
      ema_alpha=0.85,
      episode_length=400,          # 20 s per episode
      roll_sign=1.0,               # +1.0 = +X (90 deg CW looking from wrist toward cube)
      snap_tol_rad=0.35,           # ~20.0 deg alignment window
      settle_vel_rad=2.2,          # max ||cube_angvel|| (rad/s) to count as settled
      settle_steps_req=2,          # 0.10 s crisp hold before chaining next 90 deg roll
      palm_clear_z_min=0.0278,     # exact flat-on-palm cube_z (zero deadband on initial lift)
      palm_clear_z_target=0.046,   # 0.046 m clears the 39.3 mm 45-deg cube half-diagonal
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
              finger_engage=1.0,   # pulls all 4 fingertips smoothly onto cube surface (anti-splay)
              palm_clear=0.8,      # lifts cube off palm_col so 45-deg corners do not wedge
              center_keep=0.7,     # keeps cube centered in XY workspace (away from wrist/edges)
              ori_align=6.0,       # smooth dense gradient toward 90-deg target across [0, pi]
              roll_vel=3.0,        # bounded +X roll angular velocity while outside settle window
              off_axis_vel=-0.3,   # suppresses sloppy yaw/pitch spin during roll
              hwm_progress=60.0,   # one-time high-water-mark progress per flip (kills wiggle)
              settle_hold=10.0,    # pays while braking/holding inside alignment window
              completion=150.0,    # sparse bonus on crisp 90-deg settle + chains next target
              action_rate=-0.02,   # servo smoothness
              torques=-0.01,       # protects miniature SCS0009 gears
              termination=-20.0,   # drop penalty (strong without paralyzing exploration)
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


class CubeRoll90(amazing_hand_base.AmazingHandEnv):
  """Reorient a 56 mm cube by repeated 90-deg roll steps using a 4-finger off-palm cradle.

  Coordinate convention (right-handed world frame):
    +X: from wrist out toward fingers (f1, f2, f3)
    +Y: toward ring/last finger f3 (left when looking from wrist toward cube)
    -Y: toward thumb f4 (right when looking from wrist toward cube)
    +Z: upward out of palm

  Looking from the wrist along +X at the cube's -X face:
    roll_sign = +1.0 (+X axis): 90-deg CLOCKWISE (top/+Z rolls right toward thumb -Y;
                                +Y/f3 side rolls up to +Z).
    roll_sign = -1.0 (-X axis): 90-deg COUNTER-CLOCKWISE (top/+Z rolls left toward f3 +Y).
  """

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
  ):
    xml_path = (consts.ROOT_PATH / "xmls" / "scene_mjx_rubiks_solid.xml").as_posix()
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
    # Center cube in the 4-finger sweet spot, slightly forward of wrist dead zone and off palm
    self._base_cube_pos = jp.array([0.098, 0.002, 0.048])
    self._lowers = jp.array(self._mj_model.actuator_ctrlrange[:, 0])
    self._uppers = jp.array(self._mj_model.actuator_ctrlrange[:, 1])

    self._palm_sid = self._mj_model.site("grasp_site").id
    self._cube_center_sid = self._mj_model.site("cube_center").id
    self._tip_sids = jp.array(
        [self._mj_model.site(n).id for n in consts.FINGERTIP_NAMES]
    )

    sign = 1.0 if float(self._config.roll_sign) >= 0.0 else -1.0
    self._axis = jp.array([sign, 0.0, 0.0], dtype=jp.float32)
    self._q_delta_90 = math.normalize(_axis_angle_quat(self._axis, jp.array(jp.pi / 2.0)))

  def _finger_engage_score(self, data: mjx.Data) -> jax.Array:
    """Two-scale surface-flush attraction for all 4 fingertips onto the cube's faces.

    Computed in the cube's local frame so it stays invariant across arbitrary 3D orientations
    and remains smooth even if fingers start splayed far from the cube.
    """
    c_pos = data.site_xpos[self._cube_center_sid]
    c_mat = jp.reshape(data.xmat[self._cube_bid], (3, 3))
    tips_world = data.site_xpos[self._tip_sids]          # (4, 3)
    tips_loc = (tips_world - c_pos) @ c_mat              # (4, 3) in cube frame
    closest_on_cube = jp.clip(tips_loc, -0.0278, 0.0278)
    dist_to_surface = jp.linalg.norm(tips_loc - closest_on_cube, axis=-1)  # (4,)
    # Fingertip capsule radius is ~9.8 mm; target ~11 mm from surface for light non-jamming contact
    err = dist_to_surface - 0.011
    tip_scores = 0.6 * jp.exp(-120.0 * jp.square(err)) + 0.4 * jp.exp(-1200.0 * jp.square(err))
    return jp.mean(tip_scores)

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, rng_hand, rng_pos, rng_ax, rng_ang, rng_obs = jax.random.split(rng, 6)

    hand_q = jp.clip(
        self._default_pose + jax.random.uniform(rng_hand, (consts.NU,), minval=-0.08, maxval=0.08),
        self._lowers,
        self._uppers,
    )
    qpos = self._init_q.at[self._hand_qids].set(hand_q)

    pos_jitter = jax.random.uniform(
        rng_pos,
        (3,),
        minval=jp.array([-0.005, -0.005, -0.003]),
        maxval=jp.array([0.005, 0.005, 0.005]),
    )
    qpos = qpos.at[self._cube_qpos_adr : self._cube_qpos_adr + 3].set(
        self._base_cube_pos + pos_jitter
    )

    rand_ax = jax.random.normal(rng_ax, (3,))
    rand_ax = rand_ax / (jp.linalg.norm(rand_ax) + 1e-8)
    rand_ang = jax.random.uniform(rng_ang, (), minval=-0.10, maxval=0.10)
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
        "reward/finger_engage": jp.zeros(()),
        "reward/palm_clear": jp.zeros(()),
        "reward/center_keep": jp.zeros(()),
        "reward/ori_align": jp.zeros(()),
        "reward/roll_vel": jp.zeros(()),
        "reward/off_axis_vel": jp.zeros(()),
        "reward/hwm_progress": jp.zeros(()),
        "reward/settle_hold": jp.zeros(()),
        "reward/completion": jp.zeros(()),
        "reward/action_rate": jp.zeros(()),
        "reward/torques": jp.zeros(()),
        "reward/termination": jp.zeros(()),
        "reward/success": jp.zeros(()),
        "finger_engage": jp.zeros(()),
        "palm_clear": jp.zeros(()),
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

    # Off-palm cradle & engagement metrics
    finger_engage = self._finger_engage_score(data)
    z_min = float(self._config.palm_clear_z_min)
    z_tgt = float(self._config.palm_clear_z_target)
    palm_clear = jp.clip((cube_pos[2] - z_min) / max(z_tgt - z_min, 1e-4), 0.0, 1.0)
    xy_err2 = jp.sum(jp.square(cube_pos[:2] - self._base_cube_pos[:2]))
    center_keep = jp.exp(-400.0 * xy_err2)

    # Roll progress & alignment
    goal_quat = state.info["goal_quat"]
    ori_err = _quat_angle_err(cube_quat, goal_quat)
    ori_align = jp.exp(-1.5 * ori_err)

    prog = jp.clip((1.5707963 - ori_err) / 1.5707963, 0.0, 1.0)
    prev_max = state.info["max_prog"]
    new_max = jp.maximum(prev_max, prog)
    hwm_delta = jp.maximum(new_max - prev_max, 0.0)

    # Directional roll velocity (active only outside settle window, gated by centering)
    omega_roll = jp.dot(cube_angvel, self._axis)
    off_axis_vec = cube_angvel - omega_roll * self._axis
    off_axis_vel = jp.minimum(jp.sum(jp.square(off_axis_vec)), 10.0)
    outside_window = (ori_err > self._config.snap_tol_rad).astype(jp.float32)
    roll_vel = outside_window * jp.clip(omega_roll, -2.0, 2.5) * center_keep

    # Crisp settle & chain next 90-deg roll target
    in_window = ori_err <= self._config.snap_tol_rad
    is_slow = jp.linalg.norm(cube_angvel) <= self._config.settle_vel_rad
    settling = in_window & is_slow
    settle_steps = jp.where(
        settling, state.info["settle_steps"] + 1, jp.array(0, dtype=jp.int32)
    )
    completed = settle_steps >= int(self._config.settle_steps_req)

    cand_next_goal = math.normalize(math.quat_mul(self._q_delta_90, goal_quat))
    next_goal = jp.where(completed, cand_next_goal, goal_quat)
    next_err_after = _quat_angle_err(cube_quat, cand_next_goal)
    next_init_prog = jp.clip((1.5707963 - next_err_after) / 1.5707963, 0.0, 1.0)
    next_max_prog = jp.where(completed, next_init_prog, new_max)
    next_settle = jp.where(completed, jp.array(0, dtype=jp.int32), settle_steps)

    palm_dist = jp.linalg.norm(cube_pos - palm_pos)
    dropped = (cube_pos[2] < -0.02) | (palm_dist > 0.14) | jp.any(jp.isnan(data.qpos))
    done = dropped.astype(jp.float32)

    scales = self._config.reward_config.scales
    r_terms = {
        "finger_engage": finger_engage,
        "palm_clear": palm_clear,
        "center_keep": center_keep,
        "ori_align": ori_align,
        "roll_vel": roll_vel,
        "off_axis_vel": off_axis_vel,
        "hwm_progress": hwm_delta,
        "settle_hold": settling.astype(jp.float32),
        "completion": completed.astype(jp.float32),
        "action_rate": jp.sum(jp.square(action - state.info["last_act"])),
        "torques": jp.sum(jp.square(data.actuator_force)),
        "termination": done,
    }
    scaled = {k: v * scales[k] for k, v in r_terms.items()}
    reward = jp.clip(sum(scaled.values()), -50.0, 200.0)

    # Zero-camera simulated sensors: 10 Hz noisy smart-cube IMU + noisy joint encoders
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
    metrics["finger_engage"] = finger_engage
    metrics["palm_clear"] = palm_clear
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
    cube_rel_pos = cube_pos - self._base_cube_pos
    true_quat = math.normalize(data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7])
    true_q_diff = math.normalize(math.quat_mul(true_quat, math.quat_inv(info["goal_quat"])))
    true_xmat_diff = math.quat_to_mat(true_q_diff).ravel()[3:]
    ori_err = _quat_angle_err(true_quat, info["goal_quat"])
    cube_linvel = data.qvel[self._cube_dof_adr : self._cube_dof_adr + 3]
    cube_angvel = data.qvel[self._cube_dof_adr + 3 : self._cube_dof_adr + 6]
    omega_roll = jp.dot(cube_angvel, self._axis)
    tips_rel_cube = (data.site_xpos[self._tip_sids] - cube_pos).ravel()

    priv_obs = jp.concatenate([
        state_obs,
        cube_rel_pos,
        jp.array([cube_pos[2]]),
        true_xmat_diff,
        jp.array([
            ori_err,
            omega_roll,
            info["max_prog"],
            info["settle_steps"].astype(jp.float32),
        ]),
        hand_qvel,
        cube_linvel,
        cube_angvel,
        tips_rel_cube,
        data.actuator_force,
    ])
    return {"state": state_obs, "privileged_state": priv_obs}


def domain_randomize(model: mjx.Model, rng: jax.Array):
  mj_model = CubeRoll90().mj_model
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
