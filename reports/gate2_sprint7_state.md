# Gate 2 Sprint 7

| Phase | Status |
|---|---|
| 1 · Roll 3D and solver uncurl | FAILED |
| 2 · TurnU forward-retention polish | FAILED |
| 3 · Full exit gates and promotion | NOT_STARTED |
| 4 · Production NumPy export | NOT_STARTED |
| 5 · Official SIL | NOT_STARTED |
| 6 · Final report and archival | NOT_STARTED |

Run on the host CPU/GPU. Resume command:

```bash
cd /home/kelga/robotics
./rl_env/bin/python -u run_gate2_sprint7.py phase1 >> logs/gate2_sprint7_phase1_driver.log 2>&1
```

The audit found the existing per-quarter-turn clock already starts at zero and is independent of cumulative step count. Sprint 7 retains that behavior. The four-step window preserves the first three desaturation steps for the other fingers, while the thumb interpolates toward the open target across all four steps. The action history clears before the next policy action. The three-step consecutive-Yaw uncurl uses all open targets once the position condition triggers.

## Phase 1 panel

9/20, 1 drops, 0 retries. `/home/kelga/robotics/logs/gate2_sprint7_phase1`.

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/checkpoints/000015728640`

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| TurnU execution timeout | 4 | 36.4% | 1, 6, 15, 18 |
| Yaw timeout in rear palm (x < 64 mm) | 4 | 36.4% | 8, 12, 13, 20 |
| Roll execution timeout | 1 | 9.1% | 7 |
| Cube drop event | 1 | 9.1% | 14 |
| Off-seat / TurnU handoff rejection | 1 | 9.1% | 19 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 2/21 | Move 3 B | `yaw yaw yaw roll` | TurnU execution timeout | 24.0 deg | cube=[0.082, -0.0036, 0.0286] — [Move 3 B] TURN U TIMEOUT at turn 1/3 (ang=44.1 deg, cube=[0.082, -0.0036, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 6 | 21/22 | Move 22 U | `yaw yaw roll` | TurnU execution timeout | 27.4 deg | cube=[0.0899, -0.0028, 0.0286] — [Move 22 U] TURN U TIMEOUT at turn 1/3 (ang=-0.1 deg, cube=[0.0899, -0.0028, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 7 | 2/21 | Move 3 F | `yaw yaw roll` | Roll execution timeout | 27.6 deg | cube=[0.0948, -0.0081, 0.0286] — [Move 3 F] ROLL TIMEOUT (closest error=92.5 deg, peak layer twist=16.7 deg, cube=[0.0948, -0.0081, 0.0286] m, hinge=+4.9 deg) |
| 8 | 2/19 | Move 3 U' | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 28.5 deg | cube=[0.0487, 0.0074, 0.0286] — [Move 3 U'] YAW TIMEOUT (closest error=91.5 deg, peak layer twist=17.6 deg, cube=[0.0487, 0.0074, 0.0286] m, hinge=-0.0 deg) |
| 12 | 5/21 | Move 6 U' | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 35.1 deg | cube=[0.0502, 0.0063, 0.0286] — [Move 6 U'] YAW TIMEOUT (closest error=101.6 deg, peak layer twist=18.5 deg, cube=[0.0502, 0.0063, 0.0286] m, hinge=+0.1 deg) |
| 13 | 1/20 | Move 2 L' | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 13.6 deg | cube=[0.0529, 0.0047, 0.0286] — [Move 2 L'] YAW TIMEOUT (closest error=107.5 deg, peak layer twist=12.1 deg, cube=[0.0529, 0.0047, 0.0286] m, hinge=+0.2 deg) |
| 14 | 13/17 | Move 14 D | `yaw yaw yaw roll` | Cube drop event | 26.0 deg | last_rel_mm=[3.2, 2.7, -16.1] — [Move 14 D] DROPPED during TurnU (1/3)! |
| 15 | 1/20 | Move 2 B' | `yaw yaw yaw roll` | TurnU execution timeout | 27.3 deg | cube=[0.0878, 0.0056, 0.0286] — [Move 2 B'] TURN U TIMEOUT at turn 1/1 (ang=86.3 deg, cube=[0.0878, 0.0056, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 18 | 1/21 | Move 2 R2 | `roll` | TurnU execution timeout | 15.5 deg | cube=[0.0666, 0.0091, 0.0286] — [Move 2 R2] TURN U TIMEOUT at turn 1/2 (ang=-0.2 deg, cube=[0.0666, 0.0091, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 19 | 1/22 | Move 2 D' | `roll roll` | Off-seat / TurnU handoff rejection | 15.3 deg | last_rel_mm=[3.8, 3.2, -15.9] — [Move 2 D'] Cube lost its settled top-face pose during TurnU |
| 20 | 3/21 | Move 4 L' | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 27.7 deg | cube=[0.0504, 0.0062, 0.0286] — [Move 4 L'] YAW TIMEOUT (closest error=105.4 deg, peak layer twist=13.4 deg, cube=[0.0504, 0.0062, 0.0286] m, hinge=+0.1 deg) |

| Seed | Status | Drops | Retries |
|---:|---|---:|---:|
| 1 | FAIL | 0 | 0 |
| 2 | PASS | 0 | 0 |
| 3 | PASS | 0 | 0 |
| 4 | PASS | 0 | 0 |
| 5 | PASS | 0 | 0 |
| 6 | FAIL | 0 | 0 |
| 7 | FAIL | 0 | 0 |
| 8 | FAIL | 0 | 0 |
| 9 | PASS | 0 | 0 |
| 10 | PASS | 0 | 0 |
| 11 | PASS | 0 | 0 |
| 12 | FAIL | 0 | 0 |
| 13 | FAIL | 0 | 0 |
| 14 | FAIL | 1 | 0 |
| 15 | FAIL | 0 | 0 |
| 16 | PASS | 0 | 0 |
| 17 | PASS | 0 | 0 |
| 18 | FAIL | 0 | 0 |
| 19 | FAIL | 0 | 0 |
| 20 | FAIL | 0 | 0 |

Resume with `./rl_env/bin/python -u run_gate2_sprint7.py phase2`.

## Roll 1 comparison

The Roll 3D panel scored 9/20 and recorded one drop. The Roll 1 comparison keeps both supervisor edits and the same guardrails. Resume with:

```bash
cd /home/kelga/robotics
./rl_env/bin/python -u run_gate2_sprint7.py comparison >> logs/gate2_sprint7_roll1_driver.log 2>&1
```

The Phase 2 reset-bank file is ready for use if drift is measured. Its 657 settled 68-DOF entries span 76.01–97.98 mm.

## Roll 1 comparison

7/20, 0 drops, 0 retries. `/home/kelga/robotics/logs/gate2_sprint7_phase1_roll1`.

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| TurnU execution timeout | 4 | 30.8% | 1, 5, 8, 18 |
| Yaw timeout in rear palm (x < 64 mm) | 4 | 30.8% | 12, 13, 19, 20 |
| Detent slip (>= 45 deg or wrong detent) | 3 | 23.1% | 4, 7, 17 |
| Off-seat / TurnU handoff rejection | 1 | 7.7% | 14 |
| TurnU detent crossing | 1 | 7.7% | 15 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 7/21 | Move 8 U2 | `yaw roll` | TurnU execution timeout | 28.4 deg | cube=[0.0683, 0.0098, 0.0286] — [Move 8 U2] TURN U TIMEOUT at turn 2/2 (ang=90.0 deg, cube=[0.0683, 0.0098, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 4 | 8/21 | Move 9 D | `yaw roll` | Detent slip (>= 45 deg or wrong detent) | 45.3 deg | last_rel_mm=[-9.6, 2.2, -16.4] — [Move 9 D] Layer left its detent during roll: 45.3 deg |
| 5 | 5/21 | Move 6 B | `yaw roll` | TurnU execution timeout | 26.8 deg | cube=[0.0859, -0.0047, 0.0286] — [Move 6 B] TURN U TIMEOUT at turn 3/3 (ang=180.0 deg, cube=[0.0859, -0.0047, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 7 | 14/21 | Move 15 B2 | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 57.1 deg | last_rel_mm=[0.6, 2.6, -15.9] — [Move 15 B2] Layer left its detent during yaw: 57.1 deg |
| 8 | 5/19 | Move 6 U | `yaw roll` | TurnU execution timeout | 28.5 deg | cube=[0.0688, 0.0098, 0.0286] — [Move 6 U] TURN U TIMEOUT at turn 3/3 (ang=179.4 deg, cube=[0.0688, 0.0098, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 12 | 12/21 | Move 13 D | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 28.4 deg | cube=[0.0503, 0.0063, 0.0286] — [Move 13 D] YAW TIMEOUT (closest error=104.6 deg, peak layer twist=20.6 deg, cube=[0.0503, 0.0063, 0.0286] m, hinge=+0.1 deg) |
| 13 | 1/20 | Move 2 L' | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 13.6 deg | cube=[0.0529, 0.0047, 0.0286] — [Move 2 L'] YAW TIMEOUT (closest error=107.5 deg, peak layer twist=12.1 deg, cube=[0.0529, 0.0047, 0.0286] m, hinge=+0.2 deg) |
| 14 | 6/17 | Move 7 R | `roll` | Off-seat / TurnU handoff rejection | 21.7 deg | last_rel_mm=[-3.3, 3.1, -16.4] — [Move 7 R] Cube lost its settled top-face pose during TurnU |
| 15 | 4/20 | Move 5 R | `yaw yaw yaw roll` | TurnU detent crossing | 28.3 deg | last_rel_mm=[-0.5, 2.9, -16.1] — [Move 5 R] Layer passed the intended detent: 44.8 deg for target 180 deg |
| 17 | 5/20 | Move 6 B' | `yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 58.1 deg | last_rel_mm=[-4.6, 1.6, -16.5] — [Move 6 B'] Layer left its detent during roll: 58.1 deg |
| 18 | 14/21 | Move 15 B2 | `roll roll` | TurnU execution timeout | 33.4 deg | cube=[0.0857, -0.0052, 0.0286] — [Move 15 B2] TURN U TIMEOUT at turn 1/2 (ang=-0.1 deg, cube=[0.0857, -0.0052, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 19 | 3/22 | Move 4 D | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 23.1 deg | cube=[0.0368, 0.0136, 0.0286] — [Move 4 D] YAW TIMEOUT (closest error=5.4 deg, peak layer twist=22.0 deg, cube=[0.0368, 0.0136, 0.0286] m, hinge=+1.4 deg) |
| 20 | 8/21 | Move 9 R2 | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 25.7 deg | cube=[0.0507, 0.006, 0.0286] — [Move 9 R2] YAW TIMEOUT (closest error=101.1 deg, peak layer twist=12.1 deg, cube=[0.0507, 0.006, 0.0286] m, hinge=+0.1 deg) |

| Seed | Status | Drops | Retries |
|---:|---|---:|---:|
| 1 | FAIL | 0 | 0 |
| 2 | PASS | 0 | 0 |
| 3 | PASS | 0 | 0 |
| 4 | FAIL | 0 | 0 |
| 5 | FAIL | 0 | 0 |
| 6 | PASS | 0 | 0 |
| 7 | FAIL | 0 | 0 |
| 8 | FAIL | 0 | 0 |
| 9 | PASS | 0 | 0 |
| 10 | PASS | 0 | 0 |
| 11 | PASS | 0 | 0 |
| 12 | FAIL | 0 | 0 |
| 13 | FAIL | 0 | 0 |
| 14 | FAIL | 0 | 0 |
| 15 | FAIL | 0 | 0 |
| 16 | PASS | 0 | 0 |
| 17 | FAIL | 0 | 0 |
| 18 | FAIL | 0 | 0 |
| 19 | FAIL | 0 | 0 |
| 20 | FAIL | 0 | 0 |

Qualifying drift seeds 8, 14. Resume with `./rl_env/bin/python -u run_gate2_sprint7.py phase2`.

Stage 2E runs at `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-125246-turnU_stage2e_fwd_15m`. The training log is `/home/kelga/robotics/logs/gate2_sprint7_phase2/training.log`. The fallback was triggered by the Roll 1 comparison's measured 68.8 mm Turn 3 timeout on seed 8 and 72.8 mm completed late turn on seed 14. The Stage 2E trainer uses the 657-entry bank, three-completion episodes, the 82 mm quadratic drift threshold, and an 84 mm completion reward.

The zero-JAX reference SIL smoke in `logs/gate2_sprint7_sil_smoke.log` completed all five BLE quarter-turns with the Sprint 7 thumb re-index and action history behavior. Its 3-step consecutive-Yaw uncurl uses delayed, noisy camera x/y. Official 50-seed SIL still requires a qualified and promoted stack. The v7 full-gate entry point is `./run_gate2_final_evals.sh --sprint7` after composed qualification.

## Phase 2 results

Warp and CPU data `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-125246-turnU_stage2e_fwd_15m/sprint7_isolated.json`.

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-125246-turnU_stage2e_fwd_15m/checkpoints/000005242880` 72/128, 0 drops, mean x 0.08464838299742077 m, CPU 1/8. Isolated qualifier False.
- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-125246-turnU_stage2e_fwd_15m/checkpoints/000010485760` 45/128, 0 drops, mean x 0.08448886307119166 m, CPU 0/8. Isolated qualifier False.
- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-125246-turnU_stage2e_fwd_15m/checkpoints/000015728640` 39/128, 1 drops, mean x 0.08474099291542361 m, CPU 0/8. Isolated qualifier False.

8/20, 1 drops, 0 retries. `/home/kelga/robotics/logs/gate2_sprint7_phase2/000005242880`.

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-125246-turnU_stage2e_fwd_15m/checkpoints/000005242880`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/checkpoints/000015728640`

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| TurnU execution timeout | 4 | 33.3% | 1, 13, 15, 19 |
| Roll execution timeout | 3 | 25.0% | 6, 17, 18 |
| Detent slip (>= 45 deg or wrong detent) | 2 | 16.7% | 4, 12 |
| Cube drop event | 1 | 8.3% | 7 |
| Yaw timeout in rear palm (x < 64 mm) | 1 | 8.3% | 9 |
| Off-seat / TurnU handoff rejection | 1 | 8.3% | 14 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 2/21 | Move 3 B | `yaw yaw yaw roll` | TurnU execution timeout | 23.3 deg | cube=[0.0851, 0.0048, 0.0286] — [Move 3 B] TURN U TIMEOUT at turn 3/3 (ang=180.2 deg, cube=[0.0851, 0.0048, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 4 | 13/21 | Move 14 L2 | `yaw roll` | Detent slip (>= 45 deg or wrong detent) | 45.2 deg | last_rel_mm=[-12.4, 5.9, -16.4] — [Move 14 L2] Layer left its detent during roll: 45.2 deg |
| 6 | 14/22 | Move 15 L2 | `yaw roll` | Roll execution timeout | 25.5 deg | cube=[0.0939, -0.0174, 0.0286] — [Move 15 L2] ROLL TIMEOUT (closest error=90.4 deg, peak layer twist=8.2 deg, cube=[0.0939, -0.0174, 0.0286] m, hinge=+0.1 deg) |
| 7 | 9/21 | Move 10 D2 | `yaw yaw yaw roll` | Cube drop event | 39.1 deg | last_rel_mm=[-1.2, 4.0, -15.0] — [Move 10 D2] DROPPED during yaw at step 45 |
| 9 | 18/20 | Move 19 D2 | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 26.5 deg | cube=[0.0501, 0.0065, 0.0286] — [Move 19 D2] YAW TIMEOUT (closest error=92.9 deg, peak layer twist=17.3 deg, cube=[0.0501, 0.0065, 0.0286] m, hinge=+0.0 deg) |
| 12 | 7/21 | Move 8 L | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 46.0 deg | last_rel_mm=[-14.4, 2.3, -16.5] — [Move 8 L] Layer left its detent during roll: 46.0 deg |
| 13 | 4/20 | Move 5 L2 | `roll` | TurnU execution timeout | 32.6 deg | cube=[0.0858, 0.0054, 0.0286] — [Move 5 L2] TURN U TIMEOUT at turn 1/2 (ang=0.0 deg, cube=[0.0858, 0.0054, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 14 | 5/17 | Move 6 D2 | `yaw yaw roll` | Off-seat / TurnU handoff rejection | 25.8 deg | last_rel_mm=[-3.7, 3.7, -15.7] — [Move 6 D2] Cube lost its settled top-face pose during TurnU |
| 15 | 6/20 | Move 7 B2 | `roll roll` | TurnU execution timeout | 29.3 deg | cube=[0.0854, -0.004, 0.0286] — [Move 7 B2] TURN U TIMEOUT at turn 1/2 (ang=49.9 deg, cube=[0.0854, -0.004, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 17 | 1/20 | Move 2 B | `yaw yaw yaw roll` | Roll execution timeout | 22.6 deg | cube=[0.0922, -0.0037, 0.0286] — [Move 2 B] ROLL TIMEOUT (closest error=90.5 deg, peak layer twist=22.6 deg, cube=[0.0922, -0.0037, 0.0286] m, hinge=+0.0 deg) |
| 18 | 2/21 | Move 3 U' | `yaw yaw roll` | Roll execution timeout | 30.3 deg | cube=[0.0968, -0.0079, 0.0286] — [Move 3 U'] ROLL TIMEOUT (closest error=90.8 deg, peak layer twist=14.3 deg, cube=[0.0968, -0.0079, 0.0286] m, hinge=+0.2 deg) |
| 19 | 3/22 | Move 4 D | `yaw yaw roll` | TurnU execution timeout | 23.4 deg | cube=[0.0849, 0.0042, 0.0286] — [Move 4 D] TURN U TIMEOUT at turn 3/3 (ang=180.4 deg, cube=[0.0849, 0.0042, 0.0286], palm=[0.095, 0.0, 0.045]) |

| Seed | Status | Drops | Retries |
|---:|---|---:|---:|
| 1 | FAIL | 0 | 0 |
| 2 | PASS | 0 | 0 |
| 3 | PASS | 0 | 0 |
| 4 | FAIL | 0 | 0 |
| 5 | PASS | 0 | 0 |
| 6 | FAIL | 0 | 0 |
| 7 | FAIL | 1 | 0 |
| 8 | PASS | 0 | 0 |
| 9 | FAIL | 0 | 0 |
| 10 | PASS | 0 | 0 |
| 11 | PASS | 0 | 0 |
| 12 | FAIL | 0 | 0 |
| 13 | FAIL | 0 | 0 |
| 14 | FAIL | 0 | 0 |
| 15 | FAIL | 0 | 0 |
| 16 | PASS | 0 | 0 |
| 17 | FAIL | 0 | 0 |
| 18 | FAIL | 0 | 0 |
| 19 | FAIL | 0 | 0 |
| 20 | PASS | 0 | 0 |


6/20, 0 drops, 0 retries. `/home/kelga/robotics/logs/gate2_sprint7_phase2/000010485760`.

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261216-125246-turnU_stage2e_fwd_15m/checkpoints/000010485760`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/checkpoints/000015728640`

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| TurnU execution timeout | 9 | 64.3% | 1, 3, 5, 6, 10, 13, 14, 18, 19 |
| Detent slip (>= 45 deg or wrong detent) | 2 | 14.3% | 8, 12 |
| Roll execution timeout | 1 | 7.1% | 7 |
| Off-seat / TurnU handoff rejection | 1 | 7.1% | 15 |
| Yaw timeout in rear palm (x < 64 mm) | 1 | 7.1% | 20 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 1/21 | Move 2 D2 | `roll roll` | TurnU execution timeout | 16.8 deg | cube=[0.0891, 0.0015, 0.0286] — [Move 2 D2] TURN U TIMEOUT at turn 1/2 (ang=-0.0 deg, cube=[0.0891, 0.0015, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 3 | 1/21 | Move 2 D2 | `roll roll` | TurnU execution timeout | 16.4 deg | cube=[0.0968, 0.0028, 0.0286] — [Move 2 D2] TURN U TIMEOUT at turn 1/2 (ang=-0.0 deg, cube=[0.0968, 0.0028, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 5 | 9/21 | Move 10 F | `roll` | TurnU execution timeout | 26.1 deg | cube=[0.0886, -0.0033, 0.0286] — [Move 10 F] TURN U TIMEOUT at turn 2/3 (ang=90.0 deg, cube=[0.0886, -0.0033, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 6 | 15/22 | Move 16 D | `yaw roll` | TurnU execution timeout | 28.3 deg | cube=[0.0614, 0.0113, 0.0286] — [Move 16 D] TURN U TIMEOUT at turn 2/3 (ang=90.0 deg, cube=[0.0614, 0.0113, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 7 | 2/21 | Move 3 F | `yaw yaw roll` | Roll execution timeout | 25.6 deg | cube=[0.0925, -0.0079, 0.0286] — [Move 3 F] ROLL TIMEOUT (closest error=91.5 deg, peak layer twist=19.9 deg, cube=[0.0925, -0.0079, 0.0286] m, hinge=+1.6 deg) |
| 8 | 5/19 | Move 6 U | `yaw roll` | Detent slip (>= 45 deg or wrong detent) | 52.2 deg | last_rel_mm=[-16.7, 4.2, -16.4] — [Move 6 U] Layer left its detent during roll: 52.2 deg |
| 10 | 3/20 | Move 4 U2 | `yaw yaw yaw roll` | TurnU execution timeout | 21.4 deg | cube=[0.0889, -0.0057, 0.0286] — [Move 4 U2] TURN U TIMEOUT at turn 2/2 (ang=90.0 deg, cube=[0.0889, -0.0057, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 12 | 3/21 | Move 4 F' | `yaw roll` | Detent slip (>= 45 deg or wrong detent) | 48.1 deg | last_rel_mm=[-16.8, 2.3, -16.4] — [Move 4 F'] Layer left its detent during roll: 48.1 deg |
| 13 | 3/20 | Move 4 D | `roll roll` | TurnU execution timeout | 31.0 deg | cube=[0.0854, 0.0006, 0.0286] — [Move 4 D] TURN U TIMEOUT at turn 1/3 (ang=0.0 deg, cube=[0.0854, 0.0006, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 14 | 4/17 | Move 5 L2 | `roll` | TurnU execution timeout | 21.8 deg | cube=[0.0902, 0.0014, 0.0286] — [Move 5 L2] TURN U TIMEOUT at turn 1/2 (ang=-0.0 deg, cube=[0.0902, 0.0014, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 15 | 9/20 | Move 10 R' | `yaw yaw roll` | Off-seat / TurnU handoff rejection | 28.8 deg | last_rel_mm=[-0.3, 3.4, -15.9] — [Move 10 R'] Cube lost its settled top-face pose during TurnU |
| 18 | 3/21 | Move 4 R | `yaw yaw roll` | TurnU execution timeout | 33.2 deg | cube=[0.0818, 0.0015, 0.0286] — [Move 4 R] TURN U TIMEOUT at turn 1/3 (ang=0.0 deg, cube=[0.0818, 0.0015, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 19 | 2/22 | Move 3 L | `roll` | TurnU execution timeout | 17.3 deg | cube=[0.0842, 0.0034, 0.0286] — [Move 3 L] TURN U TIMEOUT at turn 2/3 (ang=91.0 deg, cube=[0.0842, 0.0034, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 20 | 10/21 | Move 11 F' | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 28.2 deg | cube=[0.0516, 0.0054, 0.0286] — [Move 11 F'] YAW TIMEOUT (closest error=104.3 deg, peak layer twist=23.9 deg, cube=[0.0516, 0.0054, 0.0286] m, hinge=+0.1 deg) |

| Seed | Status | Drops | Retries |
|---:|---|---:|---:|
| 1 | FAIL | 0 | 0 |
| 2 | PASS | 0 | 0 |
| 3 | FAIL | 0 | 0 |
| 4 | PASS | 0 | 0 |
| 5 | FAIL | 0 | 0 |
| 6 | FAIL | 0 | 0 |
| 7 | FAIL | 0 | 0 |
| 8 | FAIL | 0 | 0 |
| 9 | PASS | 0 | 0 |
| 10 | FAIL | 0 | 0 |
| 11 | PASS | 0 | 0 |
| 12 | FAIL | 0 | 0 |
| 13 | FAIL | 0 | 0 |
| 14 | FAIL | 0 | 0 |
| 15 | FAIL | 0 | 0 |
| 16 | PASS | 0 | 0 |
| 17 | PASS | 0 | 0 |
| 18 | FAIL | 0 | 0 |
| 19 | FAIL | 0 | 0 |
| 20 | FAIL | 0 | 0 |


## Sprint 7 exit

Stage 2E finished the requested 15,728,640 transitions. Its best isolated checkpoint scored 72/128 in delayed Warp and 1/8 on the five-turn CPU probe, with zero drops in both tests. The two composed candidates scored 8/20 with one drop and 6/20 with zero drops. Both were below the stop threshold. The previously verified incumbent remains 11/20 with zero drops and retries. Phases 3–6 remain NOT_STARTED.

The three-policy reference export is in `logs/gate2_sprint7_reference_export/`. Its `validation.json` contains source checkpoint paths, artifact paths, SHA-256 values, parity errors, and CPU timing. Maximum reference parity error was 1.45e-6 and mean CPU times were 0.025–0.033 ms. This was separate from production promotion and official SIL qualification.

Read the completed gates without rerunning training:

```bash
cd /home/kelga/robotics
cat logs/gate2_sprint7_phase2/matrix.json logs/AmazingHandCubeTurnUReal-20261216-125246-turnU_stage2e_fwd_15m/sprint7_isolated.json
```
