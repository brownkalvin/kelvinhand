"""Constants for Pollen Robotics Amazing Hand."""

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
