"""CPU hardware envelope mirrored from the training simulator."""
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np

JOINT_NAMES = [f"finger{i}_motor{j}" for i in range(1, 5) for j in range(1, 3)]
FINGERTIP_NAMES = [f"f{i}_tip" for i in range(1, 5)]
ROOT_PATH = (Path(__file__).resolve().parents[2] /
             "mujoco_playground/rss2025/mujoco_playground/_src/manipulation/amazing_hand")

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
      np.array([model.geom(n).id for n in FINGERTIP_NAMES]),
      np.array([model.joint(name).dofadr[0] for name in JOINT_NAMES]),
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


class DelayedPalmCamera:
  """Produce one-frame-late palm-plane positions with 2.5 mm Gaussian noise."""

  def __init__(self, xy, seed):
    self._rng = np.random.default_rng(seed)
    self._previous = np.asarray(xy[:2], dtype=np.float64).copy()
    self.xy = self._previous + self._rng.normal(0.0, 0.0025, size=2)

  def update(self, true_xy):
    self.xy = self._previous + self._rng.normal(0.0, 0.0025, size=2)
    self._previous[:] = true_xy[:2]


class HallTurnEvent:
  """Expose one discrete event from the simulated Hall target window."""

  def __init__(self):
    self.target = None
    self.triggered = False

  def arm(self, target):
    self.target = target
    self.triggered = False

  def sample(self, true_angle):
    if self.target is not None and abs(true_angle - self.target) < 0.20:
      self.triggered = True
