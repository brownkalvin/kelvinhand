# KelvinHand Windows bring-up

Run these commands from native PowerShell in `C:\kelvinhand_deploy` using the included Python 3.12 virtual environment.

```powershell
Set-Location C:\kelvinhand_deploy
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\win_env\Scripts\python.exe verify_deploy.py
.\win_env\Scripts\python.exe run_real_solver.py --mock --scramble "R U R' U'"
```

In a Git checkout, the committed Sprint 11 exports are in `deploy/models/`. Copy the three actors and `validation.json` into the Windows deployment folder as described below, or pass that directory with `--models`.

The mock loads the validated exports in `models\` by default. Use `--mock --dummy-weights` for generated models under `logs\mock_models`. Both modes use a first-order servo model, simulated gyro and turn events, and a synthetic camera seat. The dry-run starts off center to exercise the four-Roll recovery. Archived timing and per-move evidence is in `logs\real_solve_*.json`.

To rebuild the environment on the same platform, run `py -3.12 -m venv win_env`, then use that interpreter to run `-m pip install -r requirements.txt` and `install_kociemba.py`. The latter installs the upstream pure-Python path because the published Kociemba source package otherwise needs Microsoft C++ Build Tools.

## Day 1

1. Secure the hand palm-up with a catch surface below the cube and keep the actuator power cut-off within reach. Keep hands clear during powered motion. Use the Amazing Hand assembly procedure and the board's rated regulated supply. Confirm the supply can handle the measured eight-servo load. Use Space or Esc while the solver console has focus to request torque off. If the console or serial link fails, use the physical power cut-off. [Amazing Hand assembly manual](https://raw.githubusercontent.com/pollen-robotics/AmazingHand/main/docs/AmazingHand_Assembly.pdf)
2. Identify the USB adapter with `.\win_env\Scripts\python.exe drivers\sysid_servos.py --scan`. Set the COM port in `config\hardware_config.yaml`. Run the SysID command with no flags to check all eight position replies. Use Feetech's configuration tool to confirm IDs 1–8, SCS position mode, baud, mechanical travel, and each angle sign and neutral tick. Enter the measured calibration in YAML. The initial 2.5 rad/s limit is a conservative software setting. [Feetech register reference](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-scscl/)
3. Remove the cube for servo measurement. Place each joint at its calibrated neutral with travel clear for the ±0.25 rad steps. Set `calibrated: true` only after confirming the joint mapping and limits. Run `.\win_env\Scripts\python.exe drivers\sysid_servos.py --arm`. Inspect `logs\sysid_report.json` for replies from all eight servos, actual serial latency, slew and tracking error. The report compares communication timing to the 50 ms control step and the one-step simulation delay. It does not identify torque, friction or detent strength.
4. Enable Performance Mode in Cube Station and disconnect the app. Configure the cube address in YAML and run `.\win_env\Scripts\python.exe drivers\gan_i4_client.py --seconds 10`. Confirm a steady gyro stream, an initial facelet string, and exact direction and order for manual 90° turns. Confirm the frame mapping and the configured `turn_event_direction` with the hand fixture before an actor-driven solve. The initial physical pose must have U up, R along positive Y, and F along positive X. The driver verifies Gen4 frame layout and AES with fixtures. Live i4 Leap firmware compatibility requires the actual cube. [GAN i4 Leap](https://www.gancube.com/products/gan-i4-leap) · [Gen4 reference implementation](https://github.com/afedotov/gan-web-bluetooth)
5. Mount the camera overhead, with fixed lighting and a dark, matte surround. Configure the index, fixed exposure and white balance. Place the grid at the plane of the observed cube top face and express coordinates in the palm XY frame, or use an overhead geometry with measured correction for height. Click the supplied four perimeter corners in order and then the independent check point. Substitute your grid's measured coordinates in the following example.
   
   ```powershell
   .\win_env\Scripts\python.exe vision\calibrate_webcam.py --corners 45 -50 145 -50 145 50 45 50 --check-point 95 0
   .\win_env\Scripts\python.exe vision\palm_xy_tracker.py --self-test
   ```
   
   Verify the camera returns sensible x/y with the cube resting in the hand and that center error stays below 1 mm across the working region. A camera that refuses manual controls or fails the calibrated mode must be corrected before running torque.
6. Copy Sprint 11's `turn_u_54d.npz`, `yaw_54d.npz`, and `roll_54d.npz` into `models\`. Verify the actor schema with the exporter. Copy `validation.json` alongside the actors. The Sprint 11 export uses `mean`, `std`, `clip` and numbered `weight_i`/`bias_i` layers with fixed SiLU. TurnU uses quaternion, direction and time. Yaw and Roll use the last two rows of the goal-relative rotation matrix. Check exporter-side parity and role-specific observation order on the actual files before enabling torque.
7. Start with a known small scramble in the required starting pose. Use the GAN probe and the physical stop before running the powered command. The optional scramble argument cross-checks the GAN-reported initial state.
   
   ```powershell
   .\win_env\Scripts\python.exe run_real_solver.py --arm --scramble "R U R' U'"
   ```
   
   Review `logs\real_solve_*.json` for missed deadlines, confirmations, tracking failures and final facelets. The solver drops torque when its checks fail or a solve ends. Keep the catch surface in place.
