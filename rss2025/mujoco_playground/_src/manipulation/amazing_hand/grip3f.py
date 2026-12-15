"""Fresh 3-finger (thumb + middle + last) off-palm cube cradle with index (f1) free."""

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
      palm_clear_target=0.058,     # target distance from grasp_site (m) to keep cube off palm
      history_len=3,
      obs_noise=config_dict.create(
          level=1.0,
          scales=config_dict.create(
              joint_pos=0.02,
          ),
      ),
      reward_config=config_dict.create(
          scales=config_dict.create(
              grip_3f=8.0,         # f4 (thumb) + f2 (middle) + f3 (last) cradle support
              palm_clear=6.0,      # keeps cube clear of the palm cavity without dropping
              index_free=2.5,      # keeps f1 (index) clear/unclamped for turns
              steady_hold=1.5,     # gentle reward for low cube angular velocity while supported
              action_rate=-0.02,
              torques=-0.01,
              termination=-30.0,
          ),
      ),
      impl="warp",
      naconmax=60 * 1024,
      njmax=260,
  )


class CubeGrip3F(amazing_hand_base.AmazingHandEnv):
  """Hold a 56 mm cube off the palm using f4 (thumb), f2 (middle), and f3 (last) with f1 free."""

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
    self._base_cube_pos = jp.array([0.098, -0.008, 0.052])
    self._lowers = jp.array(self._mj_model.actuator_ctrlrange[:, 0])
    self._uppers = jp.array(self._mj_model.actuator_ctrlrange[:, 1])

    self._palm_sid = self._mj_model.site("grasp_site").id
    self._cube_center_sid = self._mj_model.site("cube_center").id
    self._tip_sids = jp.array(
        [self._mj_model.site(n).id for n in consts.FINGERTIP_NAMES]
    )
    self._f1_sid = self._mj_model.site("f1_tip").id
    self._f2_sid = self._mj_model.site("f2_tip").id
    self._f3_sid = self._mj_model.site("f3_tip").id
    self._f4_sid = self._mj_model.site("f4_tip").id

  def _grip_and_index_metrics(self, data: mjx.Data):
    """Smooth two-scale surface-flush attraction (~37.8 mm = 28 mm half-cube + 9.8 mm tip radius)."""
    c_pos = data.site_xpos[self._cube_center_sid]
    c_mat = jp.reshape(data.xmat[self._cube_bid], (3, 3))

    def pad_score(tip_world: jax.Array, local_target: jax.Array) -> jax.Array:
      tgt_world = c_pos + c_mat @ local_target
      err2 = jp.sum(jp.square(tip_world - tgt_world))
      return 0.6 * jp.exp(-180.0 * err2) + 0.4 * jp.exp(-1200.0 * err2)

    # f4 (thumb) on -X side, f2 (middle) on +X side, f3 (last) supporting +X/+Y underside
    t_score = pad_score(data.site_xpos[self._f4_sid], jp.array([-0.0378, -0.004, -0.004]))
    m_score = pad_score(data.site_xpos[self._f2_sid], jp.array([ 0.0378,  0.004, -0.004]))
    l_score = pad_score(data.site_xpos[self._f3_sid], jp.array([ 0.0320,  0.022, -0.022]))

    mean_3f = (t_score + m_score + l_score) / 3.0
    geom_3f = jp.cbrt(jp.maximum(t_score * m_score * l_score, 1e-9))
    grip_3f = 0.6 * mean_3f + 0.4 * geom_3f

    # Keep f1 (index) clear of the cube surface so it remains free for turns
    p1_loc = (data.site_xpos[self._f1_sid] - c_pos) @ c_mat
    box_pen_x = jp.maximum(0.029 - jp.abs(p1_loc[0]), 0.0)
    box_pen_y = jp.maximum(0.029 - jp.abs(p1_loc[1]), 0.0)
    box_pen_z = jp.maximum(0.029 - jp.abs(p1_loc[2]), 0.0)
    in_box = (jp.abs(p1_loc[0]) < 0.029) & (jp.abs(p1_loc[1]) < 0.029) & (jp.abs(p1_loc[2]) < 0.029)
    pen_dist = jp.where(
        in_box,
        jp.minimum(box_pen_x, jp.minimum(box_pen_y, box_pen_z)),
        jp.maximum(0.038 - jp.linalg.norm(p1_loc), 0.0),
    )
    index_free = jp.clip(1.0 - 25.0 * pen_dist, 0.0, 1.0)
    return grip_3f, index_free

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, rng_hand, rng_pos, rng_obs = jax.random.split(rng, 4)

    hand_q = jp.clip(
        self._default_pose + jax.random.uniform(rng_hand, (consts.NU,), minval=-0.08, maxval=0.08),
        self._lowers,
        self._uppers,
    )
    qpos = self._init_q.at[self._hand_qids].set(hand_q)

    pos_jitter = jax.random.uniform(
        rng_pos, (3,), minval=jp.array([-0.005, -0.005, -0.002]), maxval=jp.array([0.005, 0.005, 0.004])
    )
    qpos = qpos.at[self._cube_qpos_adr : self._cube_qpos_adr + 3].set(self._base_cube_pos + pos_jitter)
    qpos = qpos.at[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7].set(jp.array([1.0, 0.0, 0.0, 0.0]))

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

    h_len = int(self._config.history_len)
    info = {
        "rng": rng,
        "step": jp.array(0, dtype=jp.int32),
        "last_act": jp.zeros(self.mjx_model.nu),
        "motor_targets": hand_q,
        "qpos_hist": jp.tile(hand_q, h_len),
        "act_hist": jp.zeros(h_len * consts.NU),
    }

    obs = self._get_obs(data, info, rng_obs)
    metrics = {
        "reward/grip_3f": jp.zeros(()),
        "reward/palm_clear": jp.zeros(()),
        "reward/index_free": jp.zeros(()),
        "reward/steady_hold": jp.zeros(()),
        "reward/action_rate": jp.zeros(()),
        "reward/torques": jp.zeros(()),
        "reward/termination": jp.zeros(()),
        "grip_3f": jp.zeros(()),
        "palm_clear": jp.zeros(()),
        "index_free": jp.ones(()),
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

    data = mjx_env.step(self.mjx_model, state.data, motor_targets, self.n_substeps)

    cube_pos = data.site_xpos[self._cube_center_sid]
    palm_pos = data.site_xpos[self._palm_sid]
    palm_dist = jp.linalg.norm(cube_pos - palm_pos)
    cube_angvel = data.qvel[self._cube_dof_adr + 3 : self._cube_dof_adr + 6]
    hand_qpos = data.qpos[self._hand_qids]

    grip_3f, index_free = self._grip_and_index_metrics(data)
    # Ramps smoothly from 0 at 0.045 m up to 1.0 at palm_clear_target (0.058 m)
    palm_clear = jp.clip((palm_dist - 0.045) / max(float(self._config.palm_clear_target) - 0.045, 1e-4), 0.0, 1.0)
    steady_hold = jp.exp(-1.5 * jp.sum(jp.square(cube_angvel))) * grip_3f

    dropped = (cube_pos[2] < -0.02) | (palm_dist > 0.14) | jp.any(jp.isnan(data.qpos))
    done = dropped.astype(jp.float32)

    scales = self._config.reward_config.scales
    r_terms = {
        "grip_3f": grip_3f,
        "palm_clear": palm_clear,
        "index_free": index_free,
        "steady_hold": steady_hold,
        "action_rate": jp.sum(jp.square(action - state.info["last_act"])),
        "torques": jp.sum(jp.square(data.actuator_force)),
        "termination": done,
    }
    scaled = {k: v * scales[k] for k, v in r_terms.items()}
    reward = jp.clip(sum(scaled.values()), -50.0, 50.0)

    lvl = self._config.obs_noise.level
    sc = self._config.obs_noise.scales
    noisy_qpos = hand_qpos + lvl * sc.joint_pos * jax.random.uniform(
        rng_j, (consts.NU,), minval=-1.0, maxval=1.0
    )
    qpos_hist = jp.concatenate([noisy_qpos, state.info["qpos_hist"][:-consts.NU]])
    act_hist = jp.concatenate([action, state.info["act_hist"][:-consts.NU]])

    new_info = {
        **state.info,
        "rng": rng,
        "step": step_num,
        "last_act": action,
        "motor_targets": motor_targets,
        "qpos_hist": qpos_hist,
        "act_hist": act_hist,
    }

    obs = self._get_obs(data, new_info, rng_obs)
    metrics = dict(state.metrics)
    for k, v in scaled.items():
      metrics[f"reward/{k}"] = v
    metrics["grip_3f"] = grip_3f
    metrics["palm_clear"] = palm_clear
    metrics["index_free"] = index_free

    return state.replace(
        data=data, obs=obs, reward=reward, done=done, metrics=metrics, info=new_info
    )

  def _get_obs(
      self, data: mjx.Data, info: Dict[str, Any], rng: jax.Array
  ) -> Dict[str, jax.Array]:
    del rng
    cube_quat = math.normalize(data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7])
    state_obs = jp.concatenate([info["qpos_hist"], info["act_hist"], cube_quat])

    hand_qvel = data.qvel[self._hand_dqids]
    cube_pos = data.site_xpos[self._cube_center_sid]
    palm_pos = data.site_xpos[self._palm_sid]
    cube_rel_pos = cube_pos - palm_pos
    cube_linvel = data.qvel[self._cube_dof_adr : self._cube_dof_adr + 3]
    cube_angvel = data.qvel[self._cube_dof_adr + 3 : self._cube_dof_adr + 6]
    tips_rel_cube = (data.site_xpos[self._tip_sids] - cube_pos).ravel()

    priv_obs = jp.concatenate([
        state_obs,
        cube_rel_pos,
        hand_qvel,
        cube_linvel,
        cube_angvel,
        tips_rel_cube,
        data.actuator_force,
    ])
    return {"state": state_obs, "privileged_state": priv_obs}


def domain_randomize(model: mjx.Model, rng: jax.Array):
  mj_model = CubeGrip3F().mj_model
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
