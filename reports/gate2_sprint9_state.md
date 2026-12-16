# Gate 2 Sprint 9

| Phase | Status |
|---|---|
| 1 · Zero-training panels | PASSED |
| 2 · Bounded Roll polish | FAILED |
| 3 · Full gates, video and promotion | NOT_STARTED |
| 4 · Production export | NOT_STARTED |
| 5 · Hardware-fidelity SIL | NOT_STARTED |
| 6 · Bring-up report and archival | NOT_STARTED |

## Phase 1

20 stress seeds per panel, delay 1, full hardware DR, 10 Hz ±3° gyro, 3 inter-turn relax steps, demo physics off, zero allowed route retries.

| Panel | Status | Passed | Drops | Retries | Selection | Taxonomy |
|---|---|---:|---:|---:|---|---|
| Sprint 8 v2 | PASSED | 13/20 | 0 | 0 | Baseline | `/home/kelga/robotics/logs/gate2_sprint8_v2_roll1/taxonomy_report.md` |
| 1A | PASSED | 14/20 | 0 | 0 | Accepted | `/home/kelga/robotics/logs/gate2_sprint9_1a_roll360_guards/taxonomy_report.md` |
| 1B | PASSED | 13/20 | 0 | 0 | Rejected | `/home/kelga/robotics/logs/gate2_sprint9_1b_turnu_unstall/taxonomy_report.md` |
| 1C (0.41) | PASSED | 7/20 | 1 | 0 | Rejected | `/home/kelga/robotics/logs/gate2_sprint9_1c_scale041/taxonomy_report.md` |
| 1C (0.39) | PASSED | 10/20 | 0 | 0 | Rejected | `/home/kelga/robotics/logs/gate2_sprint9_1c_scale039/taxonomy_report.md` |

## Checkpoints

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`

## Selected flags

`--turnu-roll360-recovery on --swap-3yaw-route off --sprint9-roll360-guards on --sprint9-turnu-unstall off`

Both requested Roll overrides increase the default composed scale of 0.375. The 0.45 default applies to a Roll started at step zero.

## Remaining failures in the selected stack

| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Detent slip (>= 45 deg or wrong detent) | 3 | 50.0% | 12, 14, 15 |
| TurnU execution timeout | 1 | 16.7% | 1 |
| Roll execution timeout | 1 | 16.7% | 6 |
| Roll timeout / off-seat landing (x < 82 mm) | 1 | 16.7% | 19 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 13/21 | Move 14 U2 | `yaw yaw roll` | TurnU execution timeout | 25.7 deg | cube=[0.0833, -0.004, 0.0286] — [Move 14 U2] TURN U TIMEOUT at turn 1/2 (ang=45.5 deg, cube=[0.0833, -0.004, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 6 | 3/22 | Move 4 U | `yaw yaw yaw roll` | Roll execution timeout | 23.7 deg | cube=[0.1072, -0.0403, 0.0271] — [Move 4 U] ROLL TIMEOUT (closest error=72.8 deg, peak layer twist=15.0 deg, cube=[0.1072, -0.0403, 0.0271] m, hinge=-2.4 deg) |
| 12 | 7/21 | Move 8 L | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 46.2 deg | last_rel_mm=[-26.4, 2.3, -16.7] — [Move 8 L] Layer left its detent during roll: 46.2 deg |
| 14 | 4/17 | Move 5 L2 | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.9 deg | last_rel_mm=[-18.1, 3.2, -16.4] — [Move 5 L2] Layer left its detent during roll: 45.9 deg |
| 15 | 2/20 | Move 3 D | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.3 deg | last_rel_mm=[-3.2, -3.6, -16.5] — [Move 3 D] Layer left its detent during roll: 45.3 deg |
| 19 | 4/22 | Move 5 F' | `yaw yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 30.1 deg | cube=[0.0662, 0.0147, 0.0286] — [Move 5 F'] ROLL TIMEOUT (closest error=107.6 deg, peak layer twist=19.5 deg, cube=[0.0662, 0.0147, 0.0286] m, hinge=+0.0 deg) |

## Phase 2 details

Capturing post-Yaw and post-TurnU Roll handoffs on distinct stress seeds 101–120.

Resume command `cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_sprint9_polish.py`.

Captured `/home/kelga/robotics/logs/gate2_sprint9_phase2/composed_roll_reset_bank.npz` with handoff counts {'turn': 85, 'yaw': 142}.

Training log `/home/kelga/robotics/logs/gate2_sprint9_phase2/training.log`. Command `/home/kelga/robotics/rl_env/bin/python -u mujoco_playground/rss2025/learning/train_jax_ppo.py --env_name=AmazingHandCubeRoll90ZeroCam --impl=warp --domain_randomization --num_timesteps=12000000 --num_evals=4 --num_videos=0 --deterministic_eval --learning_rate=4e-5 --suffix=roll_stage3f_gentle_12m --load_checkpoint_path=/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480 '--playground_config_overrides={"spawn_table": "/home/kelga/robotics/logs/gate2_sprint9_phase2/composed_roll_reset_bank.npz", "max_action_delay": 2, "njmax": 180, "reward_config.scales.slice_twist": -24.5}'`.

Resume command `cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_sprint9_polish.py`.

Training completed in `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m`. Delayed Warp command `/home/kelga/robotics/rl_env/bin/python -u verify_phase4_roll.py --delayed-only --overrides '{"spawn_table": "/home/kelga/robotics/logs/gate2_sprint9_phase2/composed_roll_reset_bank.npz", "max_action_delay": 2, "njmax": 180, "reward_config.scales.slice_twist": -24.5}' --output /home/kelga/robotics/logs/gate2_sprint9_phase2/warp_metrics.json --checkpoint /home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m/checkpoints/000004259840 --checkpoint /home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m/checkpoints/000008519680 --checkpoint /home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m/checkpoints/000012779520`.

Delayed Warp results `/home/kelga/robotics/logs/gate2_sprint9_phase2/warp_metrics.json`. 1 checkpoints met all three Warp criteria.

Panel `/home/kelga/robotics/logs/gate2_sprint9_phase2/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m_000012779520` scored 9/20, 2 drops and 0 retries.

Selected result 14/20.

# Phase 4 hardware fidelity

## Summary Metrics
- **Total Seeds**: 20
- **PASS / FAIL**: 14 PASS / 6 FAIL (70.0%)
- **Exit Gate (>= 17/20)**: FAIL
- **Cube Drop Events**: 0 (seeds: None)
- **Route Retries**: 0
- **Sim Time (PASS)**: mean=289.85s | median=279.05s | min=240.80s | max=354.75s
- **Kociemba Moves (PASS)**: mean=20.6 | min=19 | max=21
- **Peak Layer Twist (PASS)**: mean=29.3 deg | max=36.8 deg
- **Peak Layer Twist (ALL)**: mean=31.4 deg | max=46.2 deg

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Detent slip (>= 45 deg or wrong detent) | 3 | 50.0% | 12, 14, 15 |
| TurnU execution timeout | 1 | 16.7% | 1 |
| Roll execution timeout | 1 | 16.7% | 6 |
| Roll timeout / off-seat landing (x < 82 mm) | 1 | 16.7% | 19 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 13/21 | Move 14 U2 | `yaw yaw roll` | TurnU execution timeout | 25.7 deg | cube=[0.0833, -0.004, 0.0286] — [Move 14 U2] TURN U TIMEOUT at turn 1/2 (ang=45.5 deg, cube=[0.0833, -0.004, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 6 | 3/22 | Move 4 U | `yaw yaw yaw roll` | Roll execution timeout | 23.7 deg | cube=[0.1072, -0.0403, 0.0271] — [Move 4 U] ROLL TIMEOUT (closest error=72.8 deg, peak layer twist=15.0 deg, cube=[0.1072, -0.0403, 0.0271] m, hinge=-2.4 deg) |
| 12 | 7/21 | Move 8 L | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 46.2 deg | last_rel_mm=[-26.4, 2.3, -16.7] — [Move 8 L] Layer left its detent during roll: 46.2 deg |
| 14 | 4/17 | Move 5 L2 | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.9 deg | last_rel_mm=[-18.1, 3.2, -16.4] — [Move 5 L2] Layer left its detent during roll: 45.9 deg |
| 15 | 2/20 | Move 3 D | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.3 deg | last_rel_mm=[-3.2, -3.6, -16.5] — [Move 3 D] Layer left its detent during roll: 45.3 deg |
| 19 | 4/22 | Move 5 F' | `yaw yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 30.1 deg | cube=[0.0662, 0.0147, 0.0286] — [Move 5 F'] ROLL TIMEOUT (closest error=107.6 deg, peak layer twist=19.5 deg, cube=[0.0662, 0.0147, 0.0286] m, hinge=+0.0 deg) |

Next command: None under the Sprint 9 gate criteria.

Captured `/home/kelga/robotics/logs/gate2_sprint9_phase2/composed_roll_reset_bank.npz` with handoff counts {'turn': 85, 'yaw': 142}.

Training completed in `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m`. Delayed Warp command `/home/kelga/robotics/rl_env/bin/python -u verify_phase4_roll.py --delayed-only --overrides '{"spawn_table": "/home/kelga/robotics/logs/gate2_sprint9_phase2/composed_roll_reset_bank.npz", "max_action_delay": 2, "njmax": 512, "reward_config.scales.slice_twist": -24.5}' --output /home/kelga/robotics/logs/gate2_sprint9_phase2/warp_metrics_nj512.json --checkpoint /home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m/checkpoints/000004259840 --checkpoint /home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m/checkpoints/000008519680 --checkpoint /home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m/checkpoints/000012779520`.

Delayed Warp results `/home/kelga/robotics/logs/gate2_sprint9_phase2/warp_metrics_nj512.json` with `njmax=512`. Training emitted constraint-buffer overflow warnings at `njmax=180`. 1 checkpoints met all three Warp criteria.

| Checkpoint | Passes | Drops | Peak twist |
|---|---:|---:|---:|
| `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m/checkpoints/000004259840` | 122/128 | 3 | 31.96° |
| `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m/checkpoints/000008519680` | 126/128 | 1 | 28.01° |
| `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m/checkpoints/000012779520` | 127/128 | 0 | 27.54° |

Panel `/home/kelga/robotics/logs/gate2_sprint9_phase2/AmazingHandCubeRoll90ZeroCam-20261216-190459-roll_stage3f_gentle_12m_000012779520` scored 9/20, 2 drops and 0 retries.

Selected result 14/20.

# Phase 4 hardware fidelity

## Summary Metrics
- **Total Seeds**: 20
- **PASS / FAIL**: 14 PASS / 6 FAIL (70.0%)
- **Exit Gate (>= 17/20)**: FAIL
- **Cube Drop Events**: 0 (seeds: None)
- **Route Retries**: 0
- **Sim Time (PASS)**: mean=289.85s | median=279.05s | min=240.80s | max=354.75s
- **Kociemba Moves (PASS)**: mean=20.6 | min=19 | max=21
- **Peak Layer Twist (PASS)**: mean=29.3 deg | max=36.8 deg
- **Peak Layer Twist (ALL)**: mean=31.4 deg | max=46.2 deg

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Detent slip (>= 45 deg or wrong detent) | 3 | 50.0% | 12, 14, 15 |
| TurnU execution timeout | 1 | 16.7% | 1 |
| Roll execution timeout | 1 | 16.7% | 6 |
| Roll timeout / off-seat landing (x < 82 mm) | 1 | 16.7% | 19 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 13/21 | Move 14 U2 | `yaw yaw roll` | TurnU execution timeout | 25.7 deg | cube=[0.0833, -0.004, 0.0286] — [Move 14 U2] TURN U TIMEOUT at turn 1/2 (ang=45.5 deg, cube=[0.0833, -0.004, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 6 | 3/22 | Move 4 U | `yaw yaw yaw roll` | Roll execution timeout | 23.7 deg | cube=[0.1072, -0.0403, 0.0271] — [Move 4 U] ROLL TIMEOUT (closest error=72.8 deg, peak layer twist=15.0 deg, cube=[0.1072, -0.0403, 0.0271] m, hinge=-2.4 deg) |
| 12 | 7/21 | Move 8 L | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 46.2 deg | last_rel_mm=[-26.4, 2.3, -16.7] — [Move 8 L] Layer left its detent during roll: 46.2 deg |
| 14 | 4/17 | Move 5 L2 | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.9 deg | last_rel_mm=[-18.1, 3.2, -16.4] — [Move 5 L2] Layer left its detent during roll: 45.9 deg |
| 15 | 2/20 | Move 3 D | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.3 deg | last_rel_mm=[-3.2, -3.6, -16.5] — [Move 3 D] Layer left its detent during roll: 45.3 deg |
| 19 | 4/22 | Move 5 F' | `yaw yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 30.1 deg | cube=[0.0662, 0.0147, 0.0286] — [Move 5 F'] ROLL TIMEOUT (closest error=107.6 deg, peak layer twist=19.5 deg, cube=[0.0662, 0.0147, 0.0286] m, hinge=+0.0 deg) |

Next command: None under the Sprint 9 gate criteria.
