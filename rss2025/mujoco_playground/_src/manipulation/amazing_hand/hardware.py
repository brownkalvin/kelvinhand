"""Shared simulated hardware for the Amazing Hand zero-camera policies."""

from typing import NamedTuple

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx
from mujoco.mjx._src import math

from mujoco_playground._src import mjx_env
from mujoco_playground._src.manipulation.amazing_hand import amazing_hand_constants as consts

# SCS0009 rated no-load speed at 6 V is 0.1 s per 60 degrees.
# Use this as a command slew limit. The simulated force limit governs loaded motion.
SERVO_SPEED_RAD_S = np.deg2rad(60) / 0.1
TORQUE_LIMIT_NM = (0.18, 0.32)  # Requested training envelope, not a measured stall range.
CUBE_FRICTION = (0.25, 0.55)
DETENT_NM = (0.003, 0.009)
MASS_SCALE = (0.85, 1.15)
GAIN_SCALE = (0.75, 1.25)
CPU_GAIN_SCALE = (0.80, 1.20)
DAMPING_SCALE = (0.70, 1.40)
FINGERTIP_FRICTION_SCALE = (0.60, 1.40)
HINGE_FRICTION_LOSS = (0.0005, 0.0020)
TURN_OVERSHOOT_LIMIT_RAD = 2.06
ENCODER_STD_RAD = 0.035
GYRO_STD_RAD = np.deg2rad(3.0)
GYRO_DRIFT_RAD_S = np.deg2rad(0.5)
GYRO_PERIOD = 2
QUEUE_DEPTH = 3


class ModelIds(NamedTuple):
  cube_bodies: np.ndarray
  cube_geoms: np.ndarray
  fingertip_geoms: np.ndarray
  hand_dofs: np.ndarray
  hinge_dof: int


def model_ids(model: mujoco.MjModel) -> ModelIds:
  return ModelIds(
      np.array([model.body(n).id for n in ("cube", "cube_layer")]),
      np.array([model.geom(n).id for n in ("cube", "cube_layer_geom")]),
      np.array([model.geom(n).id for n in consts.FINGERTIP_NAMES]),
      mjx_env.get_qvel_ids(model, consts.JOINT_NAMES),
      int(model.joint("layer_hinge").dofadr[0]),
  )


def configure_nominal(model: mujoco.MjModel) -> None:
  ids = model_ids(model)
  model.geom_friction[ids.cube_geoms, :2] = (0.35, 0.05)
  model.dof_frictionloss[ids.hinge_dof] = 0.001
  model.opt.iterations = 20
  model.opt.ls_iterations = 20
  model.actuator_forcelimited[:] = True
  model.actuator_forcerange[:] = (-0.226, 0.226)


def randomize_model(model: mjx.Model, rng: jax.Array, nominal: mujoco.MjModel, *, gain_scale=GAIN_SCALE):
  ids = model_ids(nominal)

  @jax.vmap
  def sample(key):
    keys = jax.random.split(key, 8)
    mass = jax.random.uniform(keys[0], (), minval=MASS_SCALE[0], maxval=MASS_SCALE[1])
    friction = jax.random.uniform(keys[1], (), minval=CUBE_FRICTION[0], maxval=CUBE_FRICTION[1])
    tips = jax.random.uniform(keys[2], ids.fingertip_geoms.shape,
                              minval=FINGERTIP_FRICTION_SCALE[0], maxval=FINGERTIP_FRICTION_SCALE[1])
    hinge_damping = jax.random.uniform(keys[3], (), minval=DAMPING_SCALE[0], maxval=DAMPING_SCALE[1])
    hinge_loss = jax.random.uniform(keys[4], (), minval=HINGE_FRICTION_LOSS[0], maxval=HINGE_FRICTION_LOSS[1])
    kp = jax.random.uniform(keys[5], (model.nu,), minval=gain_scale[0], maxval=gain_scale[1])
    kd = jax.random.uniform(keys[6], (model.nu,), minval=DAMPING_SCALE[0], maxval=DAMPING_SCALE[1])
    torque = jax.random.uniform(keys[7], (model.nu,), minval=TORQUE_LIMIT_NM[0], maxval=TORQUE_LIMIT_NM[1])
    geom_friction = model.geom_friction.at[ids.cube_geoms, 0].set(friction)
    geom_friction = geom_friction.at[ids.fingertip_geoms, 0].multiply(tips)
    damping = model.dof_damping.at[ids.hinge_dof].multiply(hinge_damping)
    damping = damping.at[ids.hand_dofs].multiply(kd)
    bias = model.actuator_biasprm.at[:, 1].multiply(kp).at[:, 2].multiply(kd)
    return {
        "body_mass": model.body_mass.at[ids.cube_bodies].multiply(mass),
        "body_inertia": model.body_inertia.at[ids.cube_bodies].multiply(mass),
        "geom_friction": geom_friction,
        "dof_damping": damping,
        "dof_frictionloss": model.dof_frictionloss.at[ids.hinge_dof].set(hinge_loss),
        "actuator_gainprm": model.actuator_gainprm.at[:, 0].multiply(kp),
        "actuator_biasprm": bias,
        "actuator_forcerange": jp.stack((-torque, torque), axis=-1),
    }

  fields = sample(rng)
  axes = jax.tree.map(lambda _: None, model).tree_replace(dict.fromkeys(fields, 0))
  return model.tree_replace(fields), axes


def randomize_cpu(model: mujoco.MjModel, rng: np.random.Generator) -> float:
  """Apply a seeded stress-test sample and return its detent coefficient."""
  ids = model_ids(model)
  mass = rng.uniform(*MASS_SCALE)
  model.body_mass[ids.cube_bodies] *= mass
  model.body_inertia[ids.cube_bodies] *= mass
  model.geom_friction[ids.cube_geoms, 0] = rng.uniform(*CUBE_FRICTION)
  model.geom_friction[ids.fingertip_geoms, 0] *= rng.uniform(
      *FINGERTIP_FRICTION_SCALE, size=ids.fingertip_geoms.shape
  )
  model.dof_frictionloss[ids.hinge_dof] = rng.uniform(*HINGE_FRICTION_LOSS)
  model.dof_damping[ids.hinge_dof] *= rng.uniform(*DAMPING_SCALE)
  kp = rng.uniform(*CPU_GAIN_SCALE, model.nu)
  kd = rng.uniform(*DAMPING_SCALE, size=model.nu)
  model.dof_damping[ids.hand_dofs] *= kd
  model.actuator_gainprm[:, 0] *= kp
  model.actuator_biasprm[:, 1] *= kp
  model.actuator_biasprm[:, 2] *= kd
  torque = rng.uniform(*TORQUE_LIMIT_NM, size=model.nu)
  model.actuator_forcerange[:] = np.stack((-torque, torque), axis=-1)
  return float(rng.uniform(*DETENT_NM))


def reset_info(
    rng: jax.Array,
    ctrl: jax.Array,
    quat: jax.Array,
    max_delay: int = QUEUE_DEPTH - 1,
) -> dict:
  delay_rng, drift_rng, sensor_rng = jax.random.split(rng, 3)
  return {
      "target_buffer": jp.tile(ctrl, (QUEUE_DEPTH, 1)),
      "latency_steps": jax.random.randint(delay_rng, (), 0, max_delay + 1),
      "yaw_drift_rate": jax.random.uniform(
          drift_rng, (), minval=-GYRO_DRIFT_RAD_S, maxval=GYRO_DRIFT_RAD_S
      ),
      "gyro_quat": sample_gyro(sensor_rng, quat, 0.0),
  }


def dequeue(info: dict, target: jax.Array, applied: jax.Array, dt: float):
  """Queue the requested target, then limit the delayed servo command rate."""
  buffer = jp.concatenate((target[None], info["target_buffer"][:-1]), axis=0)
  increment = SERVO_SPEED_RAD_S * dt
  delayed = jp.clip(buffer[info["latency_steps"]], applied - increment, applied + increment)
  return delayed, buffer


def noisy_joints(rng: jax.Array, joints: jax.Array) -> jax.Array:
  return joints + ENCODER_STD_RAD * jax.random.normal(rng, joints.shape)


def sample_gyro(rng: jax.Array, true_quat: jax.Array, yaw_drift) -> jax.Array:
  rotvec = GYRO_STD_RAD * jax.random.normal(rng, (3,))
  angle = jp.linalg.norm(rotvec)
  noise = math.axis_angle_to_quat(rotvec / jp.maximum(angle, 1e-8), angle)
  yaw = math.axis_angle_to_quat(jp.array([0.0, 0.0, 1.0]), jp.asarray(yaw_drift))
  return math.normalize(math.quat_mul(yaw, math.quat_mul(noise, true_quat)))


def update_gyro(rng: jax.Array, info: dict, quat: jax.Array, step, dt: float):
  return jax.lax.cond(
      step % GYRO_PERIOD == 0,
      lambda: sample_gyro(rng, quat, info["yaw_drift_rate"] * step * dt),
      lambda: info["gyro_quat"],
  )
