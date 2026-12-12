import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

RSS_ROOT = Path.home() / "robotics/mujoco_playground/rss2025"
AH_SRC = Path.home() / "robotics/AmazingHand/Demo/AHSimulation/AHSimulation/AH_Right/mjcf"
LEAP_XMLS = RSS_ROOT / "mujoco_playground/_src/manipulation/leap_hand/xmls"
AH_DIR = RSS_ROOT / "mujoco_playground/_src/manipulation/amazing_hand"
AH_XMLS = AH_DIR / "xmls"

# 1. Copy assets (STLs + cube mesh/textures)
(AH_XMLS / "assets").mkdir(parents=True, exist_ok=True)
shutil.copytree(AH_SRC / "assets", AH_XMLS / "assets", dirs_exist_ok=True)
shutil.copytree(LEAP_XMLS / "reorientation_cube_textures", AH_XMLS / "reorientation_cube_textures", dirs_exist_ok=True)
(AH_XMLS / "meshes").mkdir(parents=True, exist_ok=True)
shutil.copy2(LEAP_XMLS / "meshes/dex_cube.obj", AH_XMLS / "meshes/dex_cube.obj")

# 2. Build amazing_hand_mjx.xml from Pollen Robotics' robot.xml
tree = ET.parse(AH_SRC / "robot.xml")
root = tree.getroot()
root.attrib["model"] = "amazing_hand_rh"

# Insert MJX-tuned <option> and <custom> right after <compiler>
option = ET.Element("option", {
    "timestep": "0.005",
    "integrator": "implicitfast",
    "iterations": "10",
    "ls_iterations": "10",
})
custom = ET.Element("custom")
ET.SubElement(custom, "numeric", {"data": "30", "name": "max_contact_points"})
ET.SubElement(custom, "numeric", {"data": "16", "name": "max_geom_pairs"})
root.insert(1, option)
root.insert(2, custom)

# Tune default classes for realistic SCS0009 + low-friction passive linkage + primitive colliders
for d in root.findall(".//default"):
    cls = d.attrib.get("class")
    if cls == "mjcf":
        for j in d.findall("joint"):
            j.attrib["frictionloss"] = "0.001"
            j.attrib["damping"] = "0.002"
            j.attrib["armature"] = "0.0002"
        for p in d.findall("position"):
            p.attrib["kp"] = "3.5"
            p.attrib["dampratio"] = "1"
            p.attrib["forcerange"] = "-0.35 0.35"
        for sub in d.findall("default"):
            if sub.attrib.get("class") == "collision":
                g = sub.find("geom")
                if g is not None:
                    g.attrib.update({
                        "group": "3",
                        "contype": "2",
                        "conaffinity": "0",
                        "friction": "0.4 0.05 0.0002",
                        "solref": "0.02 1.5",
                        "solimp": "0.9 0.99 0.001",
                        "rgba": "0.2 0.6 0.9 0.3",
                    })
        # Add high-friction fingertip collider class
        tip_def = ET.SubElement(d, "default", {"class": "tip"})
        ET.SubElement(tip_def, "geom", {
            "group": "3",
            "contype": "2",
            "conaffinity": "0",
            "friction": "0.7 0.05 0.0002",
            "solref": "0.02 1.5",
            "solimp": "0.9 0.99 0.001",
            "rgba": "0.9 0.3 0.2 0.4",
        })
    # Relax equality solref to >= 2*sim_dt for float32 MJX stability
    for eq in d.findall("equality"):
        eq.attrib["solref"] = "0.01 1"
        eq.attrib["solimp"] = "0.95 0.99 0.001 0.5 2"

# Set realistic gearbox damping/armature on the 8 actuated motor joints
motor_joints = {f"finger{i}_motor{m}" for i in range(1, 5) for m in (1, 2)}
motor_count = 0
for j in root.findall(".//joint"):
    if j.attrib.get("name") in motor_joints:
        j.attrib["damping"] = "0.08"
        j.attrib["frictionloss"] = "0.01"
        j.attrib["armature"] = "0.0015"
        motor_count += 1
assert motor_count == 8, f"Expected 8 motor joints, found {motor_count}"

# Rotate hand palm-up & inject primitive colliders + sites
prox_bodies = {
    "parallel_pin_2_x_16__da4b7ddbe9d803fe3fbc70f2e822b99b": 1,
    "parallel_pin_2_x_16__da4b7ddbe9d803fe3fbc70f2e822b99b_2": 2,
    "parallel_pin_2_x_16__da4b7ddbe9d803fe3fbc70f2e822b99b_3": 3,
    "parallel_pin_2_x_16__da4b7ddbe9d803fe3fbc70f2e822b99b_4": 4,
}
dist_bodies = {
    "parallel_pin_2_x_10__fee063fca0c8b40e46bbc4ffff61d999": 1,
    "parallel_pin_2_x_10__fee063fca0c8b40e46bbc4ffff61d999_2": 2,
    "parallel_pin_2_x_10__fee063fca0c8b40e46bbc4ffff61d999_3": 3,
    "parallel_pin_2_x_10__fee063fca0c8b40e46bbc4ffff61d999_4": 4,
}

found_palm = 0
found_prox = 0
found_dist = 0
for body in root.findall(".//body"):
    bname = body.attrib.get("name", "")
    if bname == "r_wrist_interface":
        body.attrib["pos"] = "0 0 0"
        body.attrib["quat"] = "0 0.7071068 0 0.7071068"
        ET.SubElement(body, "geom", {
            "name": "palm_col",
            "class": "collision",
            "type": "box",
            "pos": "-0.013 -0.0069 0.0622",
            "size": "0.014 0.045 0.044",
        })
        ET.SubElement(body, "site", {
            "name": "grasp_site",
            "pos": "0.045 0.0 0.095",
            "group": "4",
        })
        found_palm += 1
    elif bname in prox_bodies:
        idx = prox_bodies[bname]
        ET.SubElement(body, "geom", {
            "name": f"f{idx}_prox_col",
            "class": "collision",
            "type": "box",
            "pos": "-0.0223 -0.0023 0.0052",
            "size": "0.020 0.011 0.011",
        })
        found_prox += 1
    elif bname in dist_bodies:
        idx = dist_bodies[bname]
        ET.SubElement(body, "geom", {
            "name": f"f{idx}_tip",
            "class": "tip",
            "type": "box",
            "pos": "0.0185 -0.0134 0.0023",
            "size": "0.016 0.017 0.010",
        })
        ET.SubElement(body, "site", {
            "name": f"f{idx}_tip",
            "pos": "0.032 -0.025 0.0023",
            "group": "4",
        })
        found_dist += 1

assert found_palm == 1 and found_prox == 4 and found_dist == 4, (found_palm, found_prox, found_dist)
ET.indent(tree, space="  ")
hand_xml_path = AH_XMLS / "amazing_hand_mjx.xml"
tree.write(hand_xml_path, encoding="utf-8", xml_declaration=True)

# 3. Write 56mm reorientation_cube.xml (half-size = 0.028m, mass = 0.075kg)
(AH_XMLS / "reorientation_cube.xml").write_text("""<mujoco>
  <default>
    <default class="cube">
      <geom friction=".3 0.05" contype="1" conaffinity="2" condim="3"/>
    </default>
  </default>

  <asset>
    <texture name="dexcube" type="2d" file="reorientation_cube_textures/dex_cube.png"/>
    <material name="dexcube" texture="dexcube"/>
    <mesh name="cube_mesh" file="meshes/dex_cube.obj" scale="0.028 0.028 0.028"/>
  </asset>

  <worldbody>
    <body name="cube" pos="0.095 0.0 0.045" quat="1 0 0 0" childclass="cube">
      <freejoint name="cube_freejoint"/>
      <geom type="mesh" mesh="cube_mesh" material="dexcube" contype="0" conaffinity="0" density="0" group="2"/>
      <geom name="cube" type="box" size=".028 .028 .028" mass=".075" group="3"/>
      <site name="cube_center" pos="0 0 0" group="4"/>
    </body>
  </worldbody>
</mujoco>
""")

# 4. Settle a constraint-consistent cradled home keyframe for the palm-up hand
kf_tree = ET.parse(AH_SRC / "keyframes.xml")
zero_qpos = np.fromstring(kf_tree.find(".//key").attrib["qpos"], sep=" ")

m_hand = mujoco.MjModel.from_xml_path(hand_xml_path.as_posix())
d_hand = mujoco.MjData(m_hand)
assert m_hand.nq == len(zero_qpos), f"nq mismatch: {m_hand.nq} vs {len(zero_qpos)}"
d_hand.qpos[:] = zero_qpos
home_ctrl = np.array([0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25, -0.25], dtype=float)
d_hand.ctrl[:] = home_ctrl
for _ in range(300):
    mujoco.mj_step(m_hand, d_hand)

# Compute clean cube start position centered in the cradled palm/finger cage
tip_positions = np.array([d_hand.site(f"f{i}_tip").xpos for i in range(1, 5)])
grasp_pos = d_hand.site("grasp_site").xpos.copy()
cube_start = np.array([0.092, 0.002, 0.044], dtype=float)
print("Settled fingertips (world):", np.round(tip_positions, 4).tolist())
print("Grasp site (world):        ", np.round(grasp_pos, 4).tolist())

home_qpos = np.concatenate([d_hand.qpos, cube_start, [1.0, 0.0, 0.0, 0.0]])
qpos_str = " ".join(f"{x:.7g}" for x in home_qpos)
ctrl_str = " ".join(f"{x:.7g}" for x in home_ctrl)

# 5. Write scene_mjx_cube.xml
scene_xml_path = AH_XMLS / "scene_mjx_cube.xml"
scene_xml_path.write_text(f"""<mujoco model="amazing_hand_scene">
  <include file="amazing_hand_mjx.xml"/>
  <include file="reorientation_cube.xml"/>

  <statistic center="0.10 0 0.04" extent="0.35" meansize="0.01"/>

  <visual>
    <headlight diffuse=".8 .8 .8" ambient=".2 .2 .2" specular="1 1 1"/>
    <rgba force="1 0 0 1"/>
    <global azimuth="130" elevation="-25"/>
    <map force="0.01" stiffness="500"/>
    <scale forcewidth="0.1" contactwidth="0.5" contactheight="0.2"/>
    <quality shadowsize="8192"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="1 1 1" width="800" height="800"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="1 1 1" rgb2="1 1 1" markrgb="0 0 0"
      width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0"/>
  </asset>

  <worldbody>
    <camera name="side" pos="-0.15 0.35 0.25" xyaxes="-0.783 -0.622 -0.000 0.332 -0.419 0.845"/>
    <geom name="floor" pos="0 0 -0.25" size="0 0 0.01" type="plane" material="groundplane" contype="2" conaffinity="0"/>
    <body name="goal" mocap="true" pos="0.24 0.16 0.045">
      <geom type="mesh" mesh="cube_mesh" material="dexcube" contype="0" conaffinity="0" density="0" group="2"/>
      <geom type="box" size=".028 .028 .028" contype="0" conaffinity="0" density="0" group="3"/>
    </body>
  </worldbody>

  <sensor>
    <!-- cube. -->
    <framepos name="cube_position" objtype="body" objname="cube"/>
    <framequat name="cube_orientation" objtype="body" objname="cube"/>
    <framelinvel name="cube_linvel" objtype="body" objname="cube"/>
    <frameangvel name="cube_angvel" objtype="body" objname="cube"/>
    <frameangacc name="cube_angacc" objtype="body" objname="cube"/>
    <framezaxis name="cube_upvector" objtype="body" objname="cube"/>

    <!-- hand. -->
    <framepos name="palm_position" objtype="site" objname="grasp_site"/>
    <framepos name="f1_tip_position" objtype="site" objname="f1_tip" reftype="site" refname="grasp_site"/>
    <framepos name="f2_tip_position" objtype="site" objname="f2_tip" reftype="site" refname="grasp_site"/>
    <framepos name="f3_tip_position" objtype="site" objname="f3_tip" reftype="site" refname="grasp_site"/>
    <framepos name="f4_tip_position" objtype="site" objname="f4_tip" reftype="site" refname="grasp_site"/>

    <!-- goal. -->
    <framequat name="cube_goal_orientation" objtype="body" objname="goal"/>
    <framezaxis name="cube_goal_upvector" objtype="body" objname="goal"/>
  </sensor>

  <keyframe>
    <key name="home"
      qpos="{qpos_str}"
      ctrl="{ctrl_str}"
      mpos="0.24 0.16 0.045"
      mquat="1 0 0 0"/>
  </keyframe>
</mujoco>
""")

# Verify scene loads cleanly and check home contacts
m_scene = mujoco.MjModel.from_xml_path(scene_xml_path.as_posix())
d_scene = mujoco.MjData(m_scene)
mujoco.mj_resetDataKeyframe(m_scene, d_scene, 0)
mujoco.mj_forward(m_scene, d_scene)
min_dist = min((d_scene.contact[i].dist for i in range(d_scene.ncon)), default=0.0)
print(f"Scene OK | nq={m_scene.nq} nv={m_scene.nv} nu={m_scene.nu} neq={m_scene.neq} | home ncon={d_scene.ncon} min_dist={min_dist:.4f}")

# 6. Write amazing_hand Python package
(AH_DIR / "__init__.py").write_text('"""Amazing Hand manipulation environments."""\n')

(AH_DIR / "amazing_hand_constants.py").write_text('''"""Constants for Pollen Robotics Amazing Hand."""

from mujoco_playground._src import mjx_env

ROOT_PATH = mjx_env.ROOT_PATH / "manipulation" / "amazing_hand"
CUBE_XML = ROOT_PATH / "xmls" / "scene_mjx_cube.xml"

NU = 8

JOINT_NAMES = [
    "finger1_motor1",
    "finger1_motor2",
    "finger2_motor1",
    "finger2_motor2",
    "finger3_motor1",
    "finger3_motor2",
    "finger4_motor1",
    "finger4_motor2",
]

ACTUATOR_NAMES = JOINT_NAMES

FINGERTIP_NAMES = [
    "f1_tip",
    "f2_tip",
    "f3_tip",
    "f4_tip",
]

SHELL_BODY_NAMES = [
    "parallel_pin_2_x_16__da4b7ddbe9d803fe3fbc70f2e822b99b",
    "parallel_pin_2_x_16__da4b7ddbe9d803fe3fbc70f2e822b99b_2",
    "parallel_pin_2_x_16__da4b7ddbe9d803fe3fbc70f2e822b99b_3",
    "parallel_pin_2_x_16__da4b7ddbe9d803fe3fbc70f2e822b99b_4",
    "parallel_pin_2_x_10__fee063fca0c8b40e46bbc4ffff61d999",
    "parallel_pin_2_x_10__fee063fca0c8b40e46bbc4ffff61d999_2",
    "parallel_pin_2_x_10__fee063fca0c8b40e46bbc4ffff61d999_3",
    "parallel_pin_2_x_10__fee063fca0c8b40e46bbc4ffff61d999_4",
]
''')

(AH_DIR / "base.py").write_text('''"""Base class for Amazing Hand environments."""

from typing import Any, Dict, Optional, Union

from etils import epath
import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx

from mujoco_playground._src import mjx_env
from mujoco_playground._src.manipulation.amazing_hand import amazing_hand_constants as consts


def get_assets() -> Dict[str, bytes]:
  assets = {}
  mjx_env.update_assets(assets, consts.ROOT_PATH / "xmls", "*.xml")
  mjx_env.update_assets(assets, consts.ROOT_PATH / "xmls" / "assets")
  mjx_env.update_assets(
      assets, consts.ROOT_PATH / "xmls" / "reorientation_cube_textures"
  )
  mjx_env.update_assets(assets, consts.ROOT_PATH / "xmls" / "meshes")
  return assets


class AmazingHandEnv(mjx_env.MjxEnv):
  """Base class for Pollen Robotics Amazing Hand environments."""

  def __init__(
      self,
      xml_path: str,
      config: config_dict.ConfigDict,
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ) -> None:
    super().__init__(config, config_overrides)
    self._model_assets = get_assets()
    self._mj_model = mujoco.MjModel.from_xml_string(
        epath.Path(xml_path).read_text(), assets=self._model_assets
    )
    self._mj_model.opt.timestep = self._config.sim_dt
    self._mj_model.opt.ccd_iterations = 10

    self._mj_model.vis.global_.offwidth = 3840
    self._mj_model.vis.global_.offheight = 2160

    self._mjx_model = mjx_env.put_model(
        self._mj_model, impl=self._config.impl
    )
    self._xml_path = xml_path

  def get_palm_position(self, data: mjx.Data) -> jax.Array:
    return mjx_env.get_sensor_data(self.mj_model, data, "palm_position")

  def get_cube_position(self, data: mjx.Data) -> jax.Array:
    return mjx_env.get_sensor_data(self.mj_model, data, "cube_position")

  def get_cube_orientation(self, data: mjx.Data) -> jax.Array:
    return mjx_env.get_sensor_data(self.mj_model, data, "cube_orientation")

  def get_cube_linvel(self, data: mjx.Data) -> jax.Array:
    return mjx_env.get_sensor_data(self.mj_model, data, "cube_linvel")

  def get_cube_angvel(self, data: mjx.Data) -> jax.Array:
    return mjx_env.get_sensor_data(self.mj_model, data, "cube_angvel")

  def get_cube_angacc(self, data: mjx.Data) -> jax.Array:
    return mjx_env.get_sensor_data(self.mj_model, data, "cube_angacc")

  def get_cube_upvector(self, data: mjx.Data) -> jax.Array:
    return mjx_env.get_sensor_data(self.mj_model, data, "cube_upvector")

  def get_cube_goal_orientation(self, data: mjx.Data) -> jax.Array:
    return mjx_env.get_sensor_data(self.mj_model, data, "cube_goal_orientation")

  def get_cube_goal_upvector(self, data: mjx.Data) -> jax.Array:
    return mjx_env.get_sensor_data(self.mj_model, data, "cube_goal_upvector")

  def get_fingertip_positions(self, data: mjx.Data) -> jax.Array:
    """Get fingertip positions relative to the grasp site."""
    return jp.concatenate([
        mjx_env.get_sensor_data(self.mj_model, data, f"{name}_position")
        for name in consts.FINGERTIP_NAMES
    ])

  @property
  def xml_path(self) -> str:
    return self._xml_path

  @property
  def action_size(self) -> int:
    return self._mjx_model.nu

  @property
  def mj_model(self) -> mujoco.MjModel:
    return self._mj_model

  @property
  def mjx_model(self) -> mjx.Model:
    return self._mjx_model


def uniform_quat(rng: jax.Array) -> jax.Array:
  """Generate a random quaternion from a uniform distribution."""
  u, v, w = jax.random.uniform(rng, (3,))
  return jp.array([
      jp.sqrt(1 - u) * jp.sin(2 * jp.pi * v),
      jp.sqrt(1 - u) * jp.cos(2 * jp.pi * v),
      jp.sqrt(u) * jp.sin(2 * jp.pi * w),
      jp.sqrt(u) * jp.cos(2 * jp.pi * w),
  ])
''')

(AH_DIR / "reorient.py").write_text('''"""Reorient task for Pollen Robotics Amazing Hand (56mm cube, palm-up)."""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math
import numpy as np

from mujoco_playground._src import mjx_env
from mujoco_playground._src import reward
from mujoco_playground._src.manipulation.amazing_hand import amazing_hand_constants as consts
from mujoco_playground._src.manipulation.amazing_hand import base as amazing_hand_base


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.05,
      sim_dt=0.005,
      action_scale=0.4,
      action_repeat=1,
      ema_alpha=1.0,
      episode_length=1000,
      success_threshold=0.1,
      history_len=1,
      obs_noise=config_dict.create(
          level=1.0,
          scales=config_dict.create(
              joint_pos=0.05,
              cube_pos=0.02,
              cube_ori=0.1,
          ),
          random_ori_injection_prob=0.0,
      ),
      reward_config=config_dict.create(
          scales=config_dict.create(
              orientation=5.0,
              position=0.5,
              termination=-100.0,
              hand_pose=-0.5,
              action_rate=-0.001,
              joint_vel=0.0,
              energy=-1e-3,
              stagnation=-0.5,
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
      impl="jax",
      naconmax=30 * 2048,
      njmax=180,
  )


class CubeReorient(amazing_hand_base.AmazingHandEnv):
  """Reorient a 56mm cube to match a goal orientation with the Amazing Hand."""

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ):
    super().__init__(
        xml_path=consts.CUBE_XML.as_posix(),
        config=config,
        config_overrides=config_overrides,
    )
    self._post_init()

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

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, goal_rng = jax.random.split(rng)
    goal_quat = amazing_hand_base.uniform_quat(goal_rng)

    # Start from the constraint-consistent closed-chain home keyframe and jitter motor targets.
    rng, ctrl_rng = jax.random.split(rng)
    init_ctrl = jp.clip(
        self._init_ctrl + 0.05 * jax.random.normal(ctrl_rng, (consts.NU,)),
        self._lowers,
        self._uppers,
    )

    # Randomize initial cube pose gently inside the finger cradle.
    rng, p_rng, quat_rng = jax.random.split(rng, 3)
    start_pos = self._init_cube_pos + jax.random.uniform(
        p_rng, (3,), minval=-0.008, maxval=0.008
    )
    start_quat = amazing_hand_base.uniform_quat(quat_rng)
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

    data = mjx_env.step(
        self.mjx_model, state.data, motor_targets, self.n_substeps
    )
    state.info["motor_targets"] = motor_targets

    ori_error = self._cube_orientation_error(data)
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

    done = self._get_termination(data, state.info)
    obs = self._get_obs(data, state.info)

    rewards = self._get_reward(data, action, state.info, state.metrics, done)
    rewards = {
        k: v * self._config.reward_config.scales[k] for k, v in rewards.items()
    }
    reward_val = sum(rewards.values()) * self.dt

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
    angvel_norm = jp.linalg.norm(self.get_cube_angvel(data))
    stagnation = ((ori_error > 0.25) & (angvel_norm < 0.2)).astype(float)

    return {
        "orientation": reward.tolerance(
            ori_error, (0, 0.2), margin=jp.pi, sigmoid="linear"
        ),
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
''')

# 7. Register AmazingHandCubeReorient in manipulation/__init__.py (idempotent)
manip_init = RSS_ROOT / "mujoco_playground/_src/manipulation/__init__.py"
txt = manip_init.read_text()
if "AmazingHandCubeReorient" not in txt:
    txt = txt.replace(
        "from mujoco_playground._src.manipulation.aero_hand import rotate_z as aero_hand_rotate_z",
        "from mujoco_playground._src.manipulation.aero_hand import rotate_z as aero_hand_rotate_z\n"
        "from mujoco_playground._src.manipulation.amazing_hand import reorient as amazing_hand_cube_reorient",
    )
    txt = txt.replace(
        '    "AeroCubeRotateZAxis": aero_hand_rotate_z.CubeRotateZAxis,',
        '    "AeroCubeRotateZAxis": aero_hand_rotate_z.CubeRotateZAxis,\n'
        '    "AmazingHandCubeReorient": amazing_hand_cube_reorient.CubeReorient,',
    )
    txt = txt.replace(
        '    "AeroCubeRotateZAxis": aero_hand_rotate_z.default_config,',
        '    "AeroCubeRotateZAxis": aero_hand_rotate_z.default_config,\n'
        '    "AmazingHandCubeReorient": amazing_hand_cube_reorient.default_config,',
    )
    txt = txt.replace(
        '    "AeroCubeRotateZAxis": aero_hand_rotate_z.domain_randomize,',
        '    "AeroCubeRotateZAxis": aero_hand_rotate_z.domain_randomize,\n'
        '    "AmazingHandCubeReorient": amazing_hand_cube_reorient.domain_randomize,',
    )
    manip_init.write_text(txt)
    print("Registered AmazingHandCubeReorient in manipulation/__init__.py")

# 8. Add RTX-4060-friendly PPO config in manipulation_params.py (idempotent)
params_path = RSS_ROOT / "mujoco_playground/config/manipulation_params.py"
ptxt = params_path.read_text()
if "AmazingHandCubeReorient" not in ptxt:
    block = '''  elif env_name == "AmazingHandCubeReorient":
    rl_config.num_timesteps = 100_000_000
    rl_config.num_evals = 20
    rl_config.num_minibatches = 32
    rl_config.unroll_length = 40
    rl_config.num_updates_per_batch = 4
    rl_config.discounting = 0.99
    rl_config.learning_rate = 3e-4
    rl_config.entropy_cost = 1e-2
    rl_config.num_envs = 2048
    rl_config.num_eval_envs = 128
    rl_config.batch_size = 256
    rl_config.num_resets_per_eval = 1
    rl_config.network_factory = config_dict.create(
        policy_hidden_layer_sizes=(512, 256, 128),
        value_hidden_layer_sizes=(512, 256, 128),
        policy_obs_key="state",
        value_obs_key="privileged_state",
    )
  else:'''
    assert "  else:\n    raise ValueError" in ptxt
    ptxt = ptxt.replace("  else:\n    raise ValueError", block + "\n    raise ValueError", 1)
    params_path.write_text(ptxt)
    print("Added AmazingHandCubeReorient PPO config in manipulation_params.py")

print("\n=== END-TO-END GPU SMOKE TEST ===")
import jax
import jax.numpy as jp
from mujoco_playground import registry
from mujoco_playground.config import manipulation_params

env = registry.load("AmazingHandCubeReorient")
ppo_cfg = manipulation_params.brax_ppo_config("AmazingHandCubeReorient")
rand_fn = registry.get_domain_randomizer("AmazingHandCubeReorient")

B = 1024
rng = jax.random.PRNGKey(0)
reset_fn = jax.jit(jax.vmap(env.reset))
step_fn = jax.jit(jax.vmap(env.step))

state = reset_fn(jax.random.split(rng, B))
print("obs shapes:", {k: v.shape for k, v in state.obs.items()}, "| action_size:", env.action_size)

# Warmup JIT
actions = jax.random.uniform(rng, (B, env.action_size), minval=-0.5, maxval=0.5)
state = step_fn(state, actions)
jax.block_until_ready(state.reward)

# Benchmark 20 env steps (= 200 physics substeps) x 1024 envs
t0 = time.time()
for i in range(20):
    rng, k = jax.random.split(rng)
    actions = jax.random.uniform(k, (B, env.action_size), minval=-0.5, maxval=0.5)
    state = step_fn(state, actions)
jax.block_until_ready(state.reward)
dt = time.time() - t0

has_nan = bool(jp.any(jp.isnan(state.obs["state"])) or jp.any(jp.isnan(state.reward)))
_, in_axes = rand_fn(env.mjx_model, jax.random.split(rng, 16))
print(f"20 env steps x {B} envs: {dt:.2f}s ({(20*B)/dt:,.0f} env steps/sec) | NaNs: {has_nan} | done%: {float(state.done.mean())*100:.1f}%")
print("Domain randomizer OK | PPO num_envs:", ppo_cfg.num_envs)
