# Gate 2 Sprint 4

| Phase | Status |
|---|---|
| 1 · Roll comparison and seat guard | PASSED |
| 2 · TurnU Stage 2D | PASSED |
| 3 · Negative Yaw and stress panel | FAILED |
| 4 · Full exit gates and promotion | NOT_STARTED |
| 5 · Standalone policy export | NOT_STARTED |
| 6 · SIL and camera deployment | NOT_STARTED |

## Active command

```bash
cd /home/kelga/robotics
./rl_env/bin/python -u run_gate2_sprint4.py phase1
```

Run with host CPU access. The exact Roll 3C trio and stress protocol already ran in the marathon. Phase 1 reuses those seed rows and writes the Sprint 4 reports. The opt-in seat guard uses a bounded actuator-only cradle correction after the existing three-step relax, with the same physical detent and safety checks.

## Phase 1 results

- Roll 3C scored 11/20 with 1 drops and 0 retries. Taxonomy `/home/kelga/robotics/logs/gate2_sprint4_phase1/taxonomy_report.md`.
- Seat guard scored 11/20 with 0 drops and 0 retries. Taxonomy `/home/kelga/robotics/logs/gate2_sprint4_phase1_seatguard/taxonomy_report.md`.
- Roll 3C seed 13 FAIL. [Move 10 F'] ROLL TIMEOUT (closest error=92.0 deg, peak layer twist=27.9 deg, cube=[0.0921, -0.0197, 0.0286] m, hinge=-2.8 deg)
- Roll 3C seed 14 PASS. 
- Seat guard retained: False.

Selected trio:

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`

Phase 2 resume command `cd /home/kelga/robotics && ./rl_env/bin/python -u gate2_sprint4_training.py`. Trainer log `/home/kelga/robotics/logs/gate2_sprint4_phase2/training.log`.

Phase 2 uses the 768-entry `turn_u_sprint4_reset_bank.npz`, with measured x coverage 72.0–98.0 mm and 338 entries below 84 mm. Its active trainer is `/home/kelga/robotics/logs/gate2_sprint4_phase2/training.log`. Run directory `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-102758-turnU_stage2d_15m`.

Negative Yaw registration and a 16-world Warp reset plus step passed with actor shape 16×54, finite features and axis (0, 0, −1). The planner check verified all six starting face normals and the replacement of `yaw yaw yaw roll` with `yaw_neg roll` when enabled. Once Phase 2 has a decision, the Stage 1 launch command is:

```bash
cd /home/kelga/robotics
./rl_env/bin/python -u gate2_sprint4_yaw_neg.py run > logs/gate2_sprint4_phase3_driver.log 2>&1
```


## Phase 2 results

Isolated evidence `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-102758-turnU_stage2d_15m/sprint4_isolated.json`.
- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-102758-turnU_stage2d_15m/checkpoints/000003932160` 122/128 delayed Warp, 0 drops, 86.21 mm mean quarter-turn finish, 7/8 CPU.
- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-102758-turnU_stage2d_15m/checkpoints/000007864320` 119/128 delayed Warp, 0 drops, 85.82 mm mean quarter-turn finish, 5/8 CPU.
- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-102758-turnU_stage2d_15m/checkpoints/000011796480` 123/128 delayed Warp, 0 drops, 85.96 mm mean quarter-turn finish, 4/8 CPU.
- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-102758-turnU_stage2d_15m/checkpoints/000015728640` 125/128 delayed Warp, 0 drops, 85.94 mm mean quarter-turn finish, 6/8 CPU.
- Composed 9/20, drops 0, retries 0. Taxonomy `/home/kelga/robotics/logs/gate2_sprint4_phase2/000003932160/taxonomy_report.md`.
- Composed 5/20, drops 0, retries 0. Taxonomy `/home/kelga/robotics/logs/gate2_sprint4_phase2/000015728640/taxonomy_report.md`.
- Selected TurnU `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`.


Phase 3 resume command `cd /home/kelga/robotics && ./rl_env/bin/python -u gate2_sprint4_yaw_neg.py run`.

## Independent deployment scaffolds

Reference checks are separate from the Phase 5 production export gate. The NumPy loader and exporter are in `kelvinhand/deploy/`. The three incumbent reference policies exported to `logs/gate2_sprint4_export_reference/`, with maximum Brax error 1.46e-6 and mean CPU latencies 0.030–0.036 ms using single-threaded BLAS. The installed environment has no ONNX Runtime.

`solve_sim_sil.py` is a separate supervisor. Its reference TurnU 2+3 smoke completed all five Hall events and settled with zero drops, without importing JAX, Brax or Flax. The copied CPU hardware envelope matched seeded solver parameters on seeds 1, 20 and 42. `kelvinhand/deploy/palm_xy_tracker.py --self-test` measured 0.0551 mm maximum centroid error across three synthetic perspective views. Headless OpenCV 5.1.0.95 was installed in `rl_env` for the check. A four-policy export and the official 50-seed SIL gate still require a qualified stack.

The warm-started negative-Yaw run finished at `/home/kelga/robotics/logs/AmazingHandCubeFlipYawNegReal-20261216-104137-yawNeg_stage1_15m`. Its trainer reported zero seated completions at all four checkpoints. A saved-config compatibility error during independent evaluation was corrected by allowing older configs to omit the optional dense goal-alignment term. Resume command below reuses that completed training, evaluates its checkpoints, and uses the handoff's from-scratch Stage 1 alternative only if no checkpoint qualifies.

```bash
cd /home/kelga/robotics
./rl_env/bin/python -u gate2_sprint4_yaw_neg.py run --scratch > logs/gate2_sprint4_phase3_scratch_driver.log 2>&1
```

Phase 3 resume command `cd /home/kelga/robotics && ./rl_env/bin/python -u gate2_sprint4_yaw_neg.py run`.


Warm-started negative Yaw missed Stage 1. Running the handoff's from-scratch alternative with a bounded goal-alignment reward.


The fourth, unqualified negative-Yaw reference actor exported to `logs/gate2_sprint4_export_yaw_neg_reference/yaw_neg_54d.npz` with 2.06e-6 maximum parity error and 0.031 ms mean inference. The four-actor reference SIL resume test reused its single seed log identically, recorded 689 inference calls at 0.078 ms mean, and imported no JAX, Brax or Flax. It stopped at 2/21 verified moves with zero drops and retries. This was a diagnostic, separate from `logs/phase5_sil_50/`.

The seat guard activated on seeds 4, 15 and 18. Its before/after x readings were 70.7→70.0, 65.8→65.7 and 68.8→68.8 mm. The actuator-only correction never restored forward reach in those trials.

The warm-started negative-Yaw checkpoints independently scored 0.000 seated completions per episode on all four 128-world evaluations. The from-scratch Stage 1 run is active at `/home/kelga/robotics/logs/AmazingHandCubeFlipYawNegReal-20261216-105250-yawNeg_stage1_scratch_15m`. Its trainer log is `logs/gate2_sprint4_phase3/stage1_scratch/training.log`. Use the recorded `run --scratch` command to resume without redoing completed training or Warp rows.


## Negative Yaw Stage 1 gate

- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawNegReal-20261216-105250-yawNeg_stage1_scratch_15m/checkpoints/000003932160` 0.000 completions/episode, 0/128 slips, 1/128 drops. Passed: False.
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawNegReal-20261216-105250-yawNeg_stage1_scratch_15m/checkpoints/000007864320` 0.000 completions/episode, 0/128 slips, 16/128 drops. Passed: False.
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawNegReal-20261216-105250-yawNeg_stage1_scratch_15m/checkpoints/000011796480` 0.000 completions/episode, 0/128 slips, 20/128 drops. Passed: False.
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawNegReal-20261216-105250-yawNeg_stage1_scratch_15m/checkpoints/000015728640` 0.055 completions/episode, 2/128 slips, 15/128 drops. Passed: False.

Stage 2 and composition await a passing Stage 1 checkpoint. Full evidence `/home/kelga/robotics/logs/AmazingHandCubeFlipYawNegReal-20261216-105250-yawNeg_stage1_scratch_15m/sprint4_isolated.json`.


## Sprint 4 exit decision

The best eligible stress result remains 11/20 with zero drops and retries. The seat guard tied it and was removed. The two Stage 2D TurnU candidates passed isolated gates but ranked below the incumbent in composition. Warm-started and from-scratch negative Yaw both missed the Stage 1 minimum of 4.0 seated completions per episode. The scratch winner completed 7 turns across 128 episodes (0.0546875/ep), with 2 slips and 15 drop-condition episodes. Negative Yaw Stage 2, the four-policy 20-seed qualification, the full v4 gates, the verification video, promotion, production export, official SIL, the final bring-up report, and the local commit remain pending.

The four reference checkpoints, tracker self-test and SIL smoke are recorded above. The official Phase 5 and 6 gates have no release artifacts or benchmark rows. No repository files exceed 50 MB.

The next command opens the two completed Stage 1 acceptance reports without rerunning training.

```bash
cd /home/kelga/robotics
cat logs/AmazingHandCubeFlipYawNegReal-20261216-{104137-yawNeg_stage1_15m,105250-yawNeg_stage1_scratch_15m}/sprint4_isolated.json
```
