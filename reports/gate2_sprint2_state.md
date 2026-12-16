# Gate 2 Sprint 2

| Phase | Status |
|---|---|
| 0 · Root-cause triage | PASSED |
| 1 · Yaw Stage 2C | FAILED |
| 2 · Conditional Roll training | SKIPPED |
| 3 · 20-seed matrix | NOT_STARTED |
| 4 · Full exit gates and promotion | NOT_STARTED |

## Phase 0

Locked TurnU is the exact `turnu_2` from the 8/20 matrix, `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`. Its isolated scores were 121/128 and 5/8. The handoff's 124/128 and 7/8 belong to the separate wrist-refined `turnu_1`. The matrix label and actual 8/20 configuration determine the lock.

- Yaw 1 `/home/kelga/robotics/kelvinhand/checkpoints/yaw_phase4_stage2b/000015728640`
- Yaw 2 and Stage 2C warm-start `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261215-212546-yaw_stage2b_15m/checkpoints/000011796480`. The handoff's rear-palm CPU comparisons favor it at both depths, 3/5 and 3/5 versus 1/5 and 2/5.
- Roll 1 `/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`
- Roll 2 `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261215-210019-roll_stage3b_15m/checkpoints/000015728640`

Yaw entry positions were measured immediately after pre-Yaw relaxation with an instrumented replay. All five failure signatures matched the archived solve. The replays are in `logs/gate2_sprint2_triage`.

| Seed | Start x mm | Preceding skill | Timeout x mm |
|---:|---:|---|---:|
| 9 | 83.255760 | Yaw | 32.7 |
| 12 | 72.912463 | Yaw | 47.5 |
| 14 | 73.120397 | TurnU | 51.5 |
| 15 | 75.397403 | Yaw | 35.5 |
| 20 | 82.718669 | Yaw | 47.9 |

| Slip seed | Skill | Detent N·m | Cube friction |
|---:|---|---:|---:|
| 1 | Roll | 0.006741 | 0.535139 |
| 6 | Yaw | 0.005508 | 0.352981 |
| 13 | Yaw | 0.007334 | 0.506591 |

Late TurnU failures on seeds 8, 18, 19 started at 93.5, 98.2 and 92.8 mm. By their previous quarter-turn completion their seats were 81.3, 78.5 and 82.0 mm. Mean actuator torque / detent were 0.230500 / 0.003804, 0.257066 / 0.005380, and 0.257043 / 0.004006 N·m respectively. None combine low torque and high detent. Seed 17 was a Roll timeout. One Roll slip makes Phase 2 SKIPPED.

## Phase 1 launch and resume

Stage 2C uses 70% resets at 62–82 mm, the existing settled hand bank, forward reward up to 82 mm, 82 mm completion, and a 1.3× quadratic twist weight. The composed solver provides the 68 mm Yaw-to-Roll threshold and the 82 mm forward threshold otherwise. Shared SCS0009 limits, the friction and detent ranges, and 10 Hz gyro with 3° noise and drift apply. The Stage 2C Yaw domain randomizer uses the CPU actuator gain bounds.

```bash
cd /home/kelga/robotics
./run_gate2_sprint2_yaw.sh > logs/gate2_sprint2_yaw_driver.log 2>&1
```

Run with host GPU access. If training finished, pass its run directory as the first argument to resume evaluation from the existing checkpoints.

Active run `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m`. Trainer log `/home/kelga/robotics/logs/gate2_sprint2_yaw_train_mL8G3L.log`. CPU probe seeds 9, 12, 14, 15 and 20 are the five archived rear-palm failures. Both depths use the same seeds, delay 1, and the solver's 82 mm standalone Yaw recovery criterion. Baseline policies are replayed on this fixed panel for comparison with the new checkpoints.

Evaluation-only resume command after training completes:

```bash
cd /home/kelga/robotics
./run_gate2_sprint2_yaw.sh /home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m
```

The current fixed panel yielded 1/5 at 68 mm and 3/5 at 75 mm for Yaw 1, and 0/5 and 3/5 for Yaw 2. This panel is distinct from the archived probe scores used to select the warm-start. Its baseline comparison is in `logs/gate2_sprint2_triage/rear_palm_baselines.json`.

## Phase 1 first attempt

Completed 15,728,640 transitions. Delayed Warp and CPU validation used unchanged thresholds. All four checkpoints scored 1/5 at 68 mm. The best delayed Warp checkpoint by completions was `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`. It scored 5.125 seated completions per episode, 3/128 slips, 18/128 drops, and 4/5 at 75 mm. The three earlier checkpoints reached 5/5 at 75 mm. Full evidence is in the run's `sprint2_yaw_scores.json`.

The retry starts from the final checkpoint at a 1e-4 learning rate. It keeps the 70% rear sampling, uses settled home-grip resets in 35% of rear starts, and rewards forward wrist progress. These changes address the transfer gap between open-grip Warp starts and the composed solver's varied grasps. Phase 1 remains IN_PROGRESS.

```bash
cd /home/kelga/robotics
./run_gate2_sprint2_yaw.sh --retry > logs/gate2_sprint2_yaw_retry_driver.log 2>&1
```

Active retry run `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-013643-yaw_stage2c_rear_grip_15m`. Trainer log `/home/kelga/robotics/logs/gate2_sprint2_yaw_train_KpwIvl.log`. Once the trainer reports completion, the evaluation-only resume command is:

```bash
cd /home/kelga/robotics
./run_gate2_sprint2_yaw.sh /home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-013643-yaw_stage2c_rear_grip_15m
```

## Phase 1 final acceptance results

Both 15,728,640-transition runs completed. The delayed Warp requirements were at least 3.5 seated completions per episode, slip rate at most 6%, and drop rate at most 10%. Each CPU depth required at least 4/5 recoveries. The Warp drop metric includes episodes that crossed the 56 mm dead-wrist boundary.

| Run | Checkpoint | Seated completions/ep | Warp slips | Warp drops | CPU 68 mm | CPU 75 mm |
|---|---|---:|---:|---:|---:|---:|
| Initial | 000003932160 | 4.109 | 4/128 | 34/128 | 1/5 | 5/5 |
| Initial | 000007864320 | 4.664 | 5/128 | 21/128 | 1/5 | 5/5 |
| Initial | 000011796480 | 4.797 | 7/128 | 21/128 | 1/5 | 5/5 |
| Initial | 000015728640 | 5.125 | 3/128 | 18/128 | 1/5 | 4/5 |
| Rear-grip retry | 000003932160 | 4.164 | 3/128 | 38/128 | 1/5 | 5/5 |
| Rear-grip retry | 000007864320 | 4.398 | 6/128 | 32/128 | 1/5 | 5/5 |
| Rear-grip retry | 000011796480 | 4.680 | 7/128 | 30/128 | 1/5 | 5/5 |
| Rear-grip retry | 000015728640 | 4.570 | 5/128 | 35/128 | 1/5 | 5/5 |

Best checkpoint by delayed Warp drop count was `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`. It scored 5.125 completions, 3/128 slips, 18/128 drops, 1/5 at 68 mm, and 4/5 at 75 mm. The next-best checkpoint with a clean 75 mm score by drop count and completion count was `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000011796480`. It scored 4.797 completions, 7/128 slips, 21/128 drops, 1/5 at 68 mm, and 5/5 at 75 mm. No checkpoint qualified for the matrix.

Phase 2 remains SKIPPED. Phases 3 and 4 remain NOT_STARTED. The Sprint 1 composition still supplies the latest 20-seed result of 8/20. Final v3 benchmarks, video, promotion and the local commit are pending.

## Resume from the failed Phase 1 gate

The training and probe outputs are complete. Review the fixed-panel failure traces before another recovery attempt. The next command prints the 68 mm terminal results for both runs' final checkpoints without rerunning completed work.

```bash
cd /home/kelga/robotics
rg 'YAW TIMEOUT|left its detent|Yaw recovery' logs/AmazingHandCubeFlipYawReal-20261216-{012306-yaw_stage2c_15m,013643-yaw_stage2c_rear_grip_15m}/rear_palm_probes/000015728640/68mm_seed_*.log
```

In both final checkpoints, seed 12 recovered at 68 mm. Seeds 9, 14 and 20 timed out with the cube at 44.2–51.1 mm and roughly 99–100° closest error. Seed 15 shifted from a rear-palm timeout in the first run to a 50.0° detent slip in the retry. These failures explain why the 75 mm gains did not qualify the checkpoints at 68 mm.
