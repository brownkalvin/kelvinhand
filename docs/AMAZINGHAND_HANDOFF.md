# AmazingHand Rubik’s Cube project handoff

Paths beginning with `logs/` refer to the original robotics workspace and identify artifacts recorded there.

Updated 14 December 2026. Workspace root `/home/kelga/robotics`. Paths below are relative to that root.

## Current state

**The default solver now uses one fixed split-cube contact model throughout each run.** All finger colliders stay active and friction stays at the scene values. The layer hinge remains free. Magnetic detent torque is applied at every 5 ms physics step. The solver executes a single trajectory and stops if a whole-cube motion dislodges the layer or a turn passes the intended detent. At `k_detent=0.006`, the archived three-turn scramble’s first yaw succeeded, then the roll displaced the layer by 62.2° and the solver stopped on move 1. Fixed-physics log (`logs/solve_realistic.log`)

At a fixed `k_detent=0.008`, the one-face `F` scramble solved in 9.0 seconds with zero drops. It used yaw, roll, and TurnU. The magnetic layer settled at 89.9° after the controller held the last finger targets. At the same setting, the three-move `U R F` scramble completed the first face move and stopped when the next roll dislodged the layer.

The **19-move full solve** below is an archived demo under the previous per-skill contact settings and snapshot-based route search. It started from a 20-move scramble and took 132.8 seconds of simulated time with zero drops along the selected trajectory. The simulator tested five alternate routes while planning. It remains a useful integration benchmark for those demo settings.

| Artifact | What it shows |
| --- | --- |
| Fixed-physics one-face solve (`logs/solve_realistic_F.mp4`) and log (`logs/solve_realistic_F.log`) | Scramble `F`, solution `F'`, uninterrupted yaw + roll + turn in 9.0 s at fixed `k_detent=0.008` |
| Fixed-physics attempt (`logs/solve_realistic_incomplete.mp4`) and log (`logs/solve_realistic.log`) | Continuous execution with the free magnetic hinge, showing the layer slip |
| Archived full solve video (`logs/solve_full_20move.mp4`) and log (`logs/solve_full_20move.log`) | Demo settings, 20 scramble moves, 19 solution moves, 2:16 video with the improved side view |
| Archived three-turn video (`logs/solve_3turn_recovered.mp4`) and log (`logs/solve_3turn_recovered.log`) | Demo settings, scramble `U' R F'`, solution `F R' U`, 21.4 s of simulation time, zero drops |
| Fine-tuned roll video (`logs/AmazingHandCubeReorient-20261214-141830-reorient-roll90-warmstart.hA5lOZs7/rollout_clockwise_90.mp4`) | One clockwise quarter-turn in 1.25 s, followed by half-speed playback |
| Held-out roll evaluation (`logs/AmazingHandCubeReorient-20261214-141830-reorient-roll90-warmstart.hA5lOZs7/held_out_eval.json`) and training log (`logs/reorient-roll90-warmstart.hA5lOZs7.log`) | Original checkpoint and all four saved fine-tune checkpoints evaluated on the same 128 starts |

`logs/solve_3move.mp4` is the earlier failed recording. It timed out on the first flip. `solve_3turn_recovered.mp4` is the successful recording of that exact scramble.

## How the solver works

[solve_sim.py](../solve_sim.py) owns the supervisor, Kociemba integration, sticker model, native MuJoCo execution, and video rendering.

- Kociemba takes the simulated 54-facelet state. The supervisor tracks each target face by its center color as the hand turns the whole cube. It finds a route to bring that face to world `+Z` using the saved clockwise roll around world `+X` and the positive yaw around world `+Z`.
- The TurnU policy moves the top layer in positive 90° increments. From above, this is counterclockwise. A prime move uses one increment, a half-turn uses two, and a clockwise move uses three.
- In the default mode the same split base and upper-layer colliders remain active for yaw, roll, and TurnU. A settled final layer turn must be within 0.045 rad of its detent at hinge speed at most 0.35 rad/s for six controls. The controller can briefly hold its last motor targets to let the passive detent settle. The sticker update subtracts the measured completed quarter-turns from the hinge coordinate while preserving the residual and velocity. The model still represents one active physical slice, so after whole-cube reorientation the supervisor re-indexes the settled cube by symmetry to select the next top slice.
- `--demo-physics` selects the archived settings. In that mode, reorientation locks the hinge, switches to a solid collider, and changes the contact settings by skill. `--route-retries` is available only in this mode and allows backtracking through saved simulator states. Both modes verify the target pose before crediting a move, and the solver checks all six sticker faces for completion. The renderer uses the yaw and reorientation rollouts’ azimuth of 130° and elevation of −25°, with a closer framing of the hand.

## Checkpoints in use

| Role | Exact PPO checkpoint directory | Interface |
| --- | --- | --- |
| Original reorientation and warm-start source | `kelvinhand/checkpoints/reorient_dr_600m/000602931200` | 67 actor features, 122 critic features, 8 actions |
| Fine-tuned clockwise roll | `logs/AmazingHandCubeReorient-20261214-141830-reorient-roll90-warmstart.hA5lOZs7/checkpoints/000005242880` | Same reorientation model and control layout as its source |
| Whole-cube yaw, fixed physics | `logs/AmazingHandCubeFlipYawReal-20261214-150121-flipYawReal_15m/checkpoints/000015728640` | Trained on the unlocked magnetic split cube. 54 actor features with goal-relative orientation and joint/action histories |
| Whole-cube yaw, archived demo | `logs/AmazingHandCubeFlipYaw-20261214-112124-flipYaw_s1_25m/checkpoints/000026214400` | Solid-cube yaw checkpoint with the same actor layout |
| Positive top-layer turn | `kelvinhand/checkpoints/turnU_dr_292m/000291962880` | 54 actor features with cube quaternion, joint/action histories, and command/time fields |

Use the complete checkpoint directories and their metadata if moving the project. The numbers in directory names are training-step counters for the corresponding runs.

## Training history and lessons

- The isolated `AmazingHandCubeRoll90` experiment reached 26.2M steps and settled 0 of 32 clockwise rolls in replay. Its policy mostly held the cube still. The original reorientation checkpoint settled 31 of 32 fixed-goal rolls in the historical scene. In the newer Roll90 scene and reset, it settled 10 of 32. Restoring just the original cube friction raised that to 26 of 32. The isolated checkpoint still scored 0 of 32 at the higher friction. Its roll shaping also mixes body-frame angular velocity with a world-frame roll axis.
- The successful fine-tune uses the original `AmazingHandCubeReorient` environment with `roll90.enabled=true`. It restores the actor, critic, and observation normalizer, then starts a fresh PPO optimizer. The task uses a fixed clockwise quarter-turn from a near-flat pose, the historical contact model, one 50 ms control per action, full episode resets, and fixed physics parameters for this run. The original observation layout, 20 Hz pose histories, and motor control are retained.
- The fine-tune ran for 5,242,880 new steps. On 128 matched held-out resets with seed `71301`, the original settled 127 of 128 with one drop and a median of 1.75 s among successes. The final fine-tune settled 128 of 128 with zero drops and a median of 1.25 s.
- `train_reorient_roll90.sh` launches the warm start. Relevant task code is under `mujoco_playground/rss2025/mujoco_playground/_src/manipulation/amazing_hand/`, especially `reorient.py`, `flip_cardinal.py`, `turn_u.py`, and `base.py`. The training entry point is `mujoco_playground/rss2025/learning/train_jax_ppo.py`.

## Reproduce the verified runs

Use the existing `rl_env` environment. The native solver uses MuJoCo, JAX, Brax, Kociemba, and mediapy with FFmpeg. The training launcher uses MJX/Warp on CUDA. These solver commands were verified with CPU policy inference and EGL rendering.

```bash
cd /home/kelga/robotics

# Current fixed-physics benchmark. The existing checkpoints stop on a layer slip.
MUJOCO_GL=egl JAX_PLATFORMS=cpu JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  ./rl_env/bin/python solve_sim.py --out logs/solve_realistic_replay.mp4

# The verified fixed-physics one-face solve.
MUJOCO_GL=egl JAX_PLATFORMS=cpu JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  ./rl_env/bin/python solve_sim.py --scramble F --k_detent 0.008 \
  --out logs/solve_realistic_F_replay.mp4

# The archived full solve and camera in solve_full_20move.mp4.
MUJOCO_GL=egl JAX_PLATFORMS=cpu JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  ./rl_env/bin/python solve_sim.py --demo-physics --random_moves 20 --seed 42 \
  --route-retries 240 --out logs/solve_full_20move_replay.mp4

# Reproduce the archived three-turn regression case.
MUJOCO_GL=egl JAX_PLATFORMS=cpu JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  ./rl_env/bin/python solve_sim.py --demo-physics --out logs/solve_3turn_replay.mp4

# Train again from the archived reorientation checkpoint on CUDA.
./train_reorient_roll90.sh
```

Use `--no-video` to check the physical solve quickly. The full example used only five of the 240 allowed alternate routes. Rendering took several minutes. EGL device warnings appeared in successful video runs. Confirm the actual exit status, `FULL SOLVE SUCCEEDED` line, and MP4 output. The solver writes failed attempts with an `_incomplete` suffix.

## Evidence and boundaries

- The 20-move scramble was `U2 D' F2 U2 R D2 L2 D B' D' R2 L' F2 D' F U' B L D L2`. The resulting Kociemba plan was `L U R B2 R' F U' R2 U' B' R F2 B2 L2 U L2 F2 R2 U2`.
- The reported full solve uses simulated pose and hinge readings and an initialized symbolic sticker state. Hardware control, sticker perception from a camera, and success rates across random scrambles remain unverified.
- The main MuJoCo Playground checkout contains local modifications and an untracked AmazingHand source directory. The workspace-level solver and launcher sit outside that Git checkout. Preserve the local source files, checkpoints, and logs when handing off the workspace.
