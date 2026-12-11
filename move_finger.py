import time
import numpy as np
import mujoco
import mujoco.viewer

MODEL_PATH = "Demo/AHSimulation/AHSimulation/AH_Right/mjcf/table_scene.xml"

# Load the robot blueprint and live physics state
model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

# Print all actuators and their safe min/max ranges
print(f"Loaded Amazing Hand with {model.nu} actuators:")
for i in range(model.nu):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    low, high = model.actuator_ctrlrange[i]
    print(f"  [{i}] {name}  (range: {low:.2f} to {high:.2f})")

# Calculate a safe sine wave for actuator 0
low, high = model.actuator_ctrlrange[2]
midpoint = 0.5 * (low + high)
amplitude = 0.4 * (high - low)

# Launch the passive viewer and step physics in real time
with mujoco.viewer.launch_passive(model, data) as viewer:
    start_time = time.time()
    print("\nMoving actuator [0] in a smooth wave. Close the viewer window to stop.")

    while viewer.is_running():
        step_start = time.time()

        elapsed = time.time() - start_time
        data.ctrl[2] = midpoint + amplitude * np.sin(2 * np.pi * 0.5 * elapsed)

        mujoco.mj_step(model, data)
        viewer.sync()

        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)