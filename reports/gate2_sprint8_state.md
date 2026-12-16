# Gate 2 Sprint 8

| Phase | Status |
|---|---|
| 1 · Sequential zero-training upgrades | PASSED |
| 2 · Bounded single-bottleneck polish | FAILED |
| 3 · Full exit gates and promotion | NOT_STARTED |
| 4 · Production NumPy export | NOT_STARTED |
| 5 · Official 50-seed SIL | NOT_STARTED |
| 6 · Final bring-up report and archival | NOT_STARTED |

## Resume Command

```bash
cd /home/kelga/robotics
./rl_env/bin/python -u run_gate2_sprint8.py phase1 >> logs/gate2_sprint8_phase1_driver.log 2>&1
```

## Starting Checkpoints
- **TurnU (`turnu_2`):** `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- **Yaw (`yaw_2c_15m`):** `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- **Roll 3D (`roll_3d_15m`):** `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/checkpoints/000015728640`
- **Roll 1 (fallback):** `/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`

## Pre-Phase-1 Unit Tests
- **Sprint 7 uncurl revert:** Removed `--sprint7-uncurl` (`yaw_uncurl` and `thumb_uncurl`) from `solve_sim.py`.
- **Step 1C geometry check (`--swap-3yaw-route`):** Verified all 6 face normals raise to `(0, 0, 1)`; only `B (-1, 0, 0)` swaps from `yaw yaw yaw roll` to `yaw roll roll roll` (`U, R, F, D, L` untouched).
- **Step 1B synthetic `roll × 4` check (`x = 0.067 m`, `z = 0.0286 m`):** `TurnU rollx4 forward-walk recovery` triggered cleanly, walked cube from `67.0 mm` → `95.4 mm` (`0 drops`, `20.0 deg` peak twist), preserved all 54 stickers, and solved `U'` in `41.9s`.

## Step 1A — Clean Roll 3D Promotion

Decision: Retain Roll 1 (`/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`, baseline 11/20).

10/20, 0 drops, 0 retries. `/home/kelga/robotics/logs/gate2_sprint8_1a_roll3d`.

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/checkpoints/000015728640`

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| TurnU execution timeout | 3 | 30.0% | 1, 3, 15 |
| Detent slip (>= 45 deg or wrong detent) | 3 | 30.0% | 7, 8, 19 |
| Yaw timeout in rear palm (x < 64 mm) | 2 | 20.0% | 9, 12 |
| Off-seat / TurnU handoff rejection | 1 | 10.0% | 14 |
| Roll execution timeout | 1 | 10.0% | 18 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 5/21 | Move 6 R2 | `yaw yaw roll` | TurnU execution timeout | 24.3 deg | cube=[0.0858, -0.0003, 0.0286] — [Move 6 R2] TURN U TIMEOUT at turn 1/2 (ang=0.0 deg, cube=[0.0858, -0.0003, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 3 | 6/21 | Move 7 L | `yaw yaw roll` | TurnU execution timeout | 19.1 deg | cube=[0.0869, -0.003, 0.0286] — [Move 7 L] TURN U TIMEOUT at turn 2/3 (ang=90.0 deg, cube=[0.0869, -0.003, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 7 | 9/21 | Move 10 D2 | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 53.0 deg | last_rel_mm=[1.6, 3.5, -16.0] — [Move 10 D2] Layer left its detent during yaw: 53.0 deg |
| 8 | 15/19 | Move 16 U | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 46.5 deg | last_rel_mm=[-16.5, 3.9, -16.5] — [Move 16 U] Layer left its detent during roll: 46.5 deg |
| 9 | 2/20 | Move 3 U2 | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 22.7 deg | cube=[0.0505, 0.0062, 0.0286] — [Move 3 U2] YAW TIMEOUT (closest error=93.1 deg, peak layer twist=22.4 deg, cube=[0.0505, 0.0062, 0.0286] m, hinge=+0.0 deg) |
| 12 | 5/21 | Move 6 U' | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 24.2 deg | cube=[0.051, 0.0058, 0.0286] — [Move 6 U'] YAW TIMEOUT (closest error=107.1 deg, peak layer twist=18.1 deg, cube=[0.051, 0.0058, 0.0286] m, hinge=+0.1 deg) |
| 14 | 7/17 | Move 8 L2 | `roll roll` | Off-seat / TurnU handoff rejection | 23.7 deg | last_rel_mm=[-2.7, 3.3, -15.8] — [Move 8 L2] Cube lost its settled top-face pose during TurnU |
| 15 | 1/20 | Move 2 B' | `yaw yaw yaw roll` | TurnU execution timeout | 27.3 deg | cube=[0.0878, 0.0056, 0.0286] — [Move 2 B'] TURN U TIMEOUT at turn 1/1 (ang=86.3 deg, cube=[0.0878, 0.0056, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 18 | 3/21 | Move 4 R | `yaw yaw roll` | Roll execution timeout | 31.0 deg | cube=[0.0985, -0.0249, 0.0287] — [Move 4 R] ROLL TIMEOUT (closest error=89.1 deg, peak layer twist=7.8 deg, cube=[0.0985, -0.0249, 0.0287] m, hinge=+0.1 deg) |
| 19 | 5/22 | Move 6 L2 | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 46.3 deg | last_rel_mm=[-4.0, 1.8, -16.4] — [Move 6 L2] Layer left its detent during yaw: 46.3 deg |

| Seed | Status | Drops | Retries |
|---:|---|---:|---:|
| 1 | FAIL | 0 | 0 |
| 2 | PASS | 0 | 0 |
| 3 | FAIL | 0 | 0 |
| 4 | PASS | 0 | 0 |
| 5 | PASS | 0 | 0 |
| 6 | PASS | 0 | 0 |
| 7 | FAIL | 0 | 0 |
| 8 | FAIL | 0 | 0 |
| 9 | FAIL | 0 | 0 |
| 10 | PASS | 0 | 0 |
| 11 | PASS | 0 | 0 |
| 12 | FAIL | 0 | 0 |
| 13 | PASS | 0 | 0 |
| 14 | FAIL | 0 | 0 |
| 15 | FAIL | 0 | 0 |
| 16 | PASS | 0 | 0 |
| 17 | PASS | 0 | 0 |
| 18 | FAIL | 0 | 0 |
| 19 | FAIL | 0 | 0 |
| 20 | PASS | 0 | 0 |


## Step 1B — Inter-Turn `roll x 4` Forward-Walk

Decision: DROP `--turnu-roll360-recovery` (prev best 11/20).

11/20, 0 drops, 0 retries. `/home/kelga/robotics/logs/gate2_sprint8_1b_roll360`.

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Other / unknown | 2 | 22.2% | 4, 18 |
| Yaw timeout in rear palm (x < 64 mm) | 2 | 22.2% | 12, 19 |
| Detent slip (>= 45 deg or wrong detent) | 2 | 22.2% | 13, 14 |
| TurnU execution timeout | 1 | 11.1% | 1 |
| Roll execution timeout | 1 | 11.1% | 6 |
| Off-seat / TurnU handoff rejection | 1 | 11.1% | 15 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 13/21 | Move 14 U2 | `yaw yaw roll` | TurnU execution timeout | 25.7 deg | cube=[0.0833, -0.004, 0.0286] — [Move 14 U2] TURN U TIMEOUT at turn 1/2 (ang=45.5 deg, cube=[0.0833, -0.004, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 4 | 7/21 | Move ? ? | `already up / N/A` | Other / unknown | 27.7 deg |  — [Move 8 R] Cube not aligned for rollx4 recovery |
| 6 | 3/22 | Move 4 U | `yaw yaw yaw roll` | Roll execution timeout | 23.7 deg | cube=[0.1072, -0.0403, 0.0271] — [Move 4 U] ROLL TIMEOUT (closest error=72.8 deg, peak layer twist=15.0 deg, cube=[0.1072, -0.0403, 0.0271] m, hinge=-2.4 deg) |
| 12 | 7/21 | Move 8 L | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 27.8 deg | cube=[0.0505, 0.0063, 0.0286] — [Move 8 L] YAW TIMEOUT (closest error=99.9 deg, peak layer twist=19.7 deg, cube=[0.0505, 0.0063, 0.0286] m, hinge=-1.2 deg) |
| 13 | 3/20 | Move 4 D | `roll roll` | Detent slip (>= 45 deg or wrong detent) | 45.6 deg | last_rel_mm=[-10.0, 3.6, -16.4] — [Move 4 D] Layer left its detent during roll: 45.6 deg |
| 14 | 4/17 | Move 5 L2 | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.9 deg | last_rel_mm=[-18.1, 3.2, -16.4] — [Move 5 L2] Layer left its detent during roll: 45.9 deg |
| 15 | 2/20 | Move 3 D | `roll` | Off-seat / TurnU handoff rejection | 33.7 deg | last_rel_mm=[2.1, 3.4, -15.9] — [Move 3 D] Cube lost its settled top-face pose during TurnU |
| 18 | 5/21 | Move ? ? | `already up / N/A` | Other / unknown | 31.8 deg |  — [Move 6 L] Cube not aligned for rollx4 recovery |
| 19 | 3/22 | Move 4 D | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 29.8 deg | cube=[0.0514, 0.0055, 0.0286] — [Move 4 D] YAW TIMEOUT (closest error=108.8 deg, peak layer twist=16.6 deg, cube=[0.0514, 0.0055, 0.0286] m, hinge=+0.3 deg) |

| Seed | Status | Drops | Retries |
|---:|---|---:|---:|
| 1 | FAIL | 0 | 0 |
| 2 | PASS | 0 | 0 |
| 3 | PASS | 0 | 0 |
| 4 | FAIL | 0 | 0 |
| 5 | PASS | 0 | 0 |
| 6 | FAIL | 0 | 0 |
| 7 | PASS | 0 | 0 |
| 8 | PASS | 0 | 0 |
| 9 | PASS | 0 | 0 |
| 10 | PASS | 0 | 0 |
| 11 | PASS | 0 | 0 |
| 12 | FAIL | 0 | 0 |
| 13 | FAIL | 0 | 0 |
| 14 | FAIL | 0 | 0 |
| 15 | FAIL | 0 | 0 |
| 16 | PASS | 0 | 0 |
| 17 | PASS | 0 | 0 |
| 18 | FAIL | 0 | 0 |
| 19 | FAIL | 0 | 0 |
| 20 | PASS | 0 | 0 |


## Step 1C — Surgical 3-Yaw Route Swap

Decision: DROP `--swap-3yaw-route` (prev best 11/20).

8/20, 0 drops, 0 retries. `/home/kelga/robotics/logs/gate2_sprint8_1c_r_route`.

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| TurnU execution timeout | 6 | 50.0% | 1, 3, 4, 8, 18, 19 |
| Detent slip (>= 45 deg or wrong detent) | 3 | 25.0% | 12, 13, 14 |
| Yaw timeout in rear palm (x < 64 mm) | 2 | 16.7% | 7, 15 |
| TurnU detent crossing | 1 | 8.3% | 5 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 7/21 | Move 8 U2 | `yaw roll` | TurnU execution timeout | 28.2 deg | cube=[0.0674, 0.0105, 0.0286] — [Move 8 U2] TURN U TIMEOUT at turn 2/2 (ang=89.9 deg, cube=[0.0674, 0.0105, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 3 | 11/21 | Move 12 D | `yaw roll` | TurnU execution timeout | 20.6 deg | cube=[0.0866, -0.003, 0.0286] — [Move 12 D] TURN U TIMEOUT at turn 2/3 (ang=90.0 deg, cube=[0.0866, -0.003, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 4 | 9/21 | Move 10 R | `yaw yaw roll` | TurnU execution timeout | 29.9 deg | cube=[0.0682, 0.0095, 0.0286] — [Move 10 R] TURN U TIMEOUT at turn 3/3 (ang=180.0 deg, cube=[0.0682, 0.0095, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 5 | 19/21 | Move 20 D | `roll roll` | TurnU detent crossing | 30.4 deg | last_rel_mm=[1.1, 3.2, -16.3] — [Move 20 D] Layer passed the intended detent: 39.9 deg for target 180 deg |
| 7 | 15/21 | Move 16 U' | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 35.3 deg | cube=[0.0581, -0.0008, 0.0286] — [Move 16 U'] YAW TIMEOUT (closest error=111.4 deg, peak layer twist=30.4 deg, cube=[0.0581, -0.0008, 0.0286] m, hinge=-2.2 deg) |
| 8 | 10/19 | Move 11 F | `roll` | TurnU execution timeout | 33.6 deg | cube=[0.0849, 0.0031, 0.0286] — [Move 11 F] TURN U TIMEOUT at turn 2/3 (ang=90.2 deg, cube=[0.0849, 0.0031, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 12 | 5/21 | Move 6 U' | `yaw roll roll roll` | Detent slip (>= 45 deg or wrong detent) | 46.9 deg | last_rel_mm=[-19.1, 3.8, -16.4] — [Move 6 U'] Layer left its detent during roll: 46.9 deg |
| 13 | 3/20 | Move 4 D | `roll roll` | Detent slip (>= 45 deg or wrong detent) | 45.6 deg | last_rel_mm=[-10.0, 3.6, -16.4] — [Move 4 D] Layer left its detent during roll: 45.6 deg |
| 14 | 4/17 | Move 5 L2 | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.9 deg | last_rel_mm=[-18.1, 3.2, -16.4] — [Move 5 L2] Layer left its detent during roll: 45.9 deg |
| 15 | 2/20 | Move 3 D | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 28.9 deg | cube=[0.038, 0.0214, 0.0285] — [Move 3 D] YAW TIMEOUT (closest error=0.9 deg, peak layer twist=24.3 deg, cube=[0.038, 0.0214, 0.0285] m, hinge=-1.3 deg) |
| 18 | 5/21 | Move 6 L | `roll` | TurnU execution timeout | 31.8 deg | cube=[0.0671, 0.0078, 0.0286] — [Move 6 L] TURN U TIMEOUT at turn 2/3 (ang=90.0 deg, cube=[0.0671, 0.0078, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 19 | 2/22 | Move 3 L | `roll` | TurnU execution timeout | 28.9 deg | cube=[0.0658, 0.0095, 0.0286] — [Move 3 L] TURN U TIMEOUT at turn 2/3 (ang=89.8 deg, cube=[0.0658, 0.0095, 0.0286], palm=[0.095, 0.0, 0.045]) |

| Seed | Status | Drops | Retries |
|---:|---|---:|---:|
| 1 | FAIL | 0 | 0 |
| 2 | PASS | 0 | 0 |
| 3 | FAIL | 0 | 0 |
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
| 17 | PASS | 0 | 0 |
| 18 | FAIL | 0 | 0 |
| 19 | FAIL | 0 | 0 |
| 20 | PASS | 0 | 0 |


## Phase 1 Summary Comparison

| Step | Description | Score | Drops | Retries | Kept? |
|---|---|---:|---:|---:|---|
| Baseline | Clean `turnu_2 + yaw_2c_15m + roll_1` | 11/20 | 0 | 0 | Baseline |
| 1A | Clean `Roll 3D` promotion | 10/20 | 0 | 0 | False |
| 1B | `+ --turnu-roll360-recovery on` | 11/20 | 0 | 0 | False |
| 1C | `+ --swap-3yaw-route on` | 8/20 | 0 | 0 | False |

**Phase 1 Winning Stack (11/20, 0 drops, 0 retries):**
- Flags: `--turnu-roll360-recovery off --swap-3yaw-route off`
- Output: `/home/kelga/robotics/logs/gate2_sprint3_matrix_20/turnu_2_yaw_2c_15m_roll_1/taxonomy_report.md`


## Phase 1 (Fix A: `next_skill=remaining[0]` + Fix B: upright-only `rollx4`)

| Candidate | Roll Checkpoint | Score | Drops | Retries |
|---|---|---:|---:|---:|
| `roll1` | `checkpoints/000011796480` | 10/20 | 0 | 0 |
| `roll3d_15m` | `AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/000015728640` | 8/20 | 0 | 0 |
| `roll3d_10m` | `AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/000010485760` | 10/20 | 1 | 0 |

### Winning Panel (`roll1`)

10/20, 0 drops, 0 retries. `/home/kelga/robotics/logs/gate2_sprint8_fix_roll1`.

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Yaw timeout in rear palm (x < 64 mm) | 4 | 40.0% | 5, 8, 12, 19 |
| Off-seat / TurnU handoff rejection | 2 | 20.0% | 4, 15 |
| Detent slip (>= 45 deg or wrong detent) | 2 | 20.0% | 13, 14 |
| TurnU execution timeout | 1 | 10.0% | 1 |
| Roll execution timeout | 1 | 10.0% | 6 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 13/21 | Move 14 U2 | `yaw yaw roll` | TurnU execution timeout | 25.7 deg | cube=[0.0833, -0.004, 0.0286] — [Move 14 U2] TURN U TIMEOUT at turn 1/2 (ang=45.5 deg, cube=[0.0833, -0.004, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 4 | 8/21 | Move 9 D | `yaw roll` | Off-seat / TurnU handoff rejection | 27.7 deg | last_rel_mm=[2.4, 3.4, -16.4] — [Move 9 D] Cube lost its settled top-face pose during TurnU |
| 5 | 16/21 | Move 17 U | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 29.0 deg | cube=[0.0348, 0.0133, 0.0286] — [Move 17 U] YAW TIMEOUT (closest error=5.8 deg, peak layer twist=16.3 deg, cube=[0.0348, 0.0133, 0.0286] m, hinge=+1.6 deg) |
| 6 | 3/22 | Move 4 U | `yaw yaw yaw roll` | Roll execution timeout | 23.7 deg | cube=[0.1072, -0.0403, 0.0271] — [Move 4 U] ROLL TIMEOUT (closest error=72.8 deg, peak layer twist=15.0 deg, cube=[0.1072, -0.0403, 0.0271] m, hinge=-2.4 deg) |
| 8 | 9/19 | Move 10 R' | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 35.9 deg | cube=[0.0374, 0.0199, 0.0284] — [Move 10 R'] YAW TIMEOUT (closest error=0.2 deg, peak layer twist=27.9 deg, cube=[0.0374, 0.0199, 0.0284] m, hinge=-0.3 deg) |
| 12 | 5/21 | Move 6 U' | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 24.3 deg | cube=[0.0363, 0.0145, 0.0286] — [Move 6 U'] YAW TIMEOUT (closest error=8.2 deg, peak layer twist=17.8 deg, cube=[0.0363, 0.0145, 0.0286] m, hinge=+0.4 deg) |
| 13 | 3/20 | Move 4 D | `roll roll` | Detent slip (>= 45 deg or wrong detent) | 45.6 deg | last_rel_mm=[-10.0, 3.6, -16.4] — [Move 4 D] Layer left its detent during roll: 45.6 deg |
| 14 | 4/17 | Move 5 L2 | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.9 deg | last_rel_mm=[-18.1, 3.2, -16.4] — [Move 5 L2] Layer left its detent during roll: 45.9 deg |
| 15 | 2/20 | Move 3 D | `roll` | Off-seat / TurnU handoff rejection | 33.7 deg | last_rel_mm=[2.1, 3.4, -15.9] — [Move 3 D] Cube lost its settled top-face pose during TurnU |
| 19 | 3/22 | Move 4 D | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 29.8 deg | cube=[0.0371, 0.0118, 0.0286] — [Move 4 D] YAW TIMEOUT (closest error=8.2 deg, peak layer twist=21.4 deg, cube=[0.0371, 0.0118, 0.0286] m, hinge=+1.3 deg) |

| Seed | Status | Drops | Retries |
|---:|---|---:|---:|
| 1 | FAIL | 0 | 0 |
| 2 | PASS | 0 | 0 |
| 3 | PASS | 0 | 0 |
| 4 | FAIL | 0 | 0 |
| 5 | FAIL | 0 | 0 |
| 6 | FAIL | 0 | 0 |
| 7 | PASS | 0 | 0 |
| 8 | FAIL | 0 | 0 |
| 9 | PASS | 0 | 0 |
| 10 | PASS | 0 | 0 |
| 11 | PASS | 0 | 0 |
| 12 | FAIL | 0 | 0 |
| 13 | FAIL | 0 | 0 |
| 14 | FAIL | 0 | 0 |
| 15 | FAIL | 0 | 0 |
| 16 | PASS | 0 | 0 |
| 17 | PASS | 0 | 0 |
| 18 | PASS | 0 | 0 |
| 19 | FAIL | 0 | 0 |
| 20 | PASS | 0 | 0 |


## Phase 1 v2 (Fix B + Fix C1 post-TurnU square-up + Fix C2 pre-Yaw < 74 mm guard)

| Candidate | Roll Checkpoint | Score | Drops | Retries |
|---|---|---:|---:|---:|
| `roll1` | `checkpoints/000011796480` | 13/20 | 0 | 0 |
| `roll3d_15m` | `AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/000015728640` | 11/20 | 0 | 0 |

### Winning Panel (`roll1`)

13/20, 0 drops, 0 retries. `/home/kelga/robotics/logs/gate2_sprint8_v2_roll1`.

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Detent slip (>= 45 deg or wrong detent) | 3 | 42.9% | 13, 14, 15 |
| Yaw timeout in rear palm (x < 64 mm) | 2 | 28.6% | 12, 19 |
| TurnU execution timeout | 1 | 14.3% | 1 |
| Roll execution timeout | 1 | 14.3% | 6 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 13/21 | Move 14 U2 | `yaw yaw roll` | TurnU execution timeout | 25.7 deg | cube=[0.0833, -0.004, 0.0286] — [Move 14 U2] TURN U TIMEOUT at turn 1/2 (ang=45.5 deg, cube=[0.0833, -0.004, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 6 | 3/22 | Move 4 U | `yaw yaw yaw roll` | Roll execution timeout | 23.7 deg | cube=[0.1072, -0.0403, 0.0271] — [Move 4 U] ROLL TIMEOUT (closest error=72.8 deg, peak layer twist=15.0 deg, cube=[0.1072, -0.0403, 0.0271] m, hinge=-2.4 deg) |
| 12 | 7/21 | Move 8 L | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 27.8 deg | cube=[0.0505, 0.0063, 0.0286] — [Move 8 L] YAW TIMEOUT (closest error=99.9 deg, peak layer twist=19.7 deg, cube=[0.0505, 0.0063, 0.0286] m, hinge=-1.2 deg) |
| 13 | 3/20 | Move 4 D | `roll roll` | Detent slip (>= 45 deg or wrong detent) | 45.6 deg | last_rel_mm=[-10.0, 3.6, -16.4] — [Move 4 D] Layer left its detent during roll: 45.6 deg |
| 14 | 4/17 | Move 5 L2 | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.9 deg | last_rel_mm=[-18.1, 3.2, -16.4] — [Move 5 L2] Layer left its detent during roll: 45.9 deg |
| 15 | 2/20 | Move 3 D | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.3 deg | last_rel_mm=[-3.2, -3.6, -16.5] — [Move 3 D] Layer left its detent during roll: 45.3 deg |
| 19 | 3/22 | Move 4 D | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 29.8 deg | cube=[0.0514, 0.0055, 0.0286] — [Move 4 D] YAW TIMEOUT (closest error=108.8 deg, peak layer twist=16.6 deg, cube=[0.0514, 0.0055, 0.0286] m, hinge=+0.3 deg) |

| Seed | Status | Drops | Retries |
|---:|---|---:|---:|
| 1 | FAIL | 0 | 0 |
| 2 | PASS | 0 | 0 |
| 3 | PASS | 0 | 0 |
| 4 | PASS | 0 | 0 |
| 5 | PASS | 0 | 0 |
| 6 | FAIL | 0 | 0 |
| 7 | PASS | 0 | 0 |
| 8 | PASS | 0 | 0 |
| 9 | PASS | 0 | 0 |
| 10 | PASS | 0 | 0 |
| 11 | PASS | 0 | 0 |
| 12 | FAIL | 0 | 0 |
| 13 | FAIL | 0 | 0 |
| 14 | FAIL | 0 | 0 |
| 15 | FAIL | 0 | 0 |
| 16 | PASS | 0 | 0 |
| 17 | PASS | 0 | 0 |
| 18 | PASS | 0 | 0 |
| 19 | FAIL | 0 | 0 |
| 20 | PASS | 0 | 0 |


Training `roll_stage3e_15m` (warm-start from `roll_3d_15m/000015728640`, 1.25x `slice_twist=-27.5`, `lr=8e-5`, `max_action_delay=2`).

- Trainer log: `/home/kelga/robotics/logs/gate2_sprint8_phase2/training.log`
- Resume command: `cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_sprint8.py phase2 >> logs/gate2_sprint8_phase2_driver.log 2>&1`

## Phase 2 Results (`roll_stage3e_15m`)

Isolated Warp data: `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-183606-roll_stage3e_15m/sprint8_isolated.json`.

- `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-183606-roll_stage3e_15m/checkpoints/000005242880`: 126/128, 0 drops, peak twist 28.33 deg (isolated gate >=123/128: True)
- `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-183606-roll_stage3e_15m/checkpoints/000010485760`: 126/128, 0 drops, peak twist 33.63 deg (isolated gate >=123/128: True)
- `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-183606-roll_stage3e_15m/checkpoints/000015728640`: 127/128, 0 drops, peak twist 29.34 deg (isolated gate >=123/128: True)

11/20, 0 drops, 0 retries. `/home/kelga/robotics/logs/gate2_sprint8_phase2/000015728640`.

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-183606-roll_stage3e_15m/checkpoints/000015728640`

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Yaw timeout in rear palm (x < 64 mm) | 3 | 33.3% | 5, 12, 19 |
| TurnU execution timeout | 2 | 22.2% | 1, 18 |
| Roll execution timeout | 2 | 22.2% | 7, 13 |
| Detent slip (>= 45 deg or wrong detent) | 2 | 22.2% | 8, 15 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 1/21 | Move 2 D2 | `roll roll` | TurnU execution timeout | 19.4 deg | cube=[0.0844, -0.0032, 0.0286] — [Move 2 D2] TURN U TIMEOUT at turn 2/2 (ang=129.7 deg, cube=[0.0844, -0.0032, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 5 | 14/21 | Move 15 U | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 27.6 deg | cube=[0.0504, 0.0063, 0.0286] — [Move 15 U] YAW TIMEOUT (closest error=101.6 deg, peak layer twist=22.1 deg, cube=[0.0504, 0.0063, 0.0286] m, hinge=+0.2 deg) |
| 7 | 1/21 | Move 2 L2 | `yaw roll` | Roll execution timeout | 29.7 deg | cube=[0.0925, -0.012, 0.0286] — [Move 2 L2] ROLL TIMEOUT (closest error=92.1 deg, peak layer twist=29.7 deg, cube=[0.0925, -0.012, 0.0286] m, hinge=+0.1 deg) |
| 8 | 8/19 | Move 9 B | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 55.0 deg | last_rel_mm=[2.3, 2.2, -15.9] — [Move 9 B] Layer left its detent during yaw: 55.0 deg |
| 12 | 5/21 | Move 6 U' | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 23.6 deg | cube=[0.0512, 0.0057, 0.0286] — [Move 6 U'] YAW TIMEOUT (closest error=100.5 deg, peak layer twist=20.3 deg, cube=[0.0512, 0.0057, 0.0286] m, hinge=+0.1 deg) |
| 13 | 2/20 | Move 3 U' | `yaw yaw roll` | Roll execution timeout | 31.6 deg | cube=[0.0939, -0.0035, 0.0286] — [Move 3 U'] ROLL TIMEOUT (closest error=89.0 deg, peak layer twist=21.9 deg, cube=[0.0939, -0.0035, 0.0286] m, hinge=-1.0 deg) |
| 15 | 1/20 | Move 2 B' | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 45.2 deg | last_rel_mm=[-9.6, -3.0, -16.4] — [Move 2 B'] Layer left its detent during roll: 45.2 deg |
| 18 | 1/21 | Move 2 R2 | `roll` | TurnU execution timeout | 13.2 deg | cube=[0.0792, 0.0021, 0.0286] — [Move 2 R2] TURN U TIMEOUT at turn 1/2 (ang=0.0 deg, cube=[0.0792, 0.0021, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 19 | 10/22 | Move 11 D2 | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 32.0 deg | cube=[0.0378, 0.0134, 0.0286] — [Move 11 D2] YAW TIMEOUT (closest error=8.1 deg, peak layer twist=22.7 deg, cube=[0.0378, 0.0134, 0.0286] m, hinge=+0.9 deg) |

| Seed | Status | Drops | Retries |
|---:|---|---:|---:|
| 1 | FAIL | 0 | 0 |
| 2 | PASS | 0 | 0 |
| 3 | PASS | 0 | 0 |
| 4 | PASS | 0 | 0 |
| 5 | FAIL | 0 | 0 |
| 6 | PASS | 0 | 0 |
| 7 | FAIL | 0 | 0 |
| 8 | FAIL | 0 | 0 |
| 9 | PASS | 0 | 0 |
| 10 | PASS | 0 | 0 |
| 11 | PASS | 0 | 0 |
| 12 | FAIL | 0 | 0 |
| 13 | FAIL | 0 | 0 |
| 14 | PASS | 0 | 0 |
| 15 | FAIL | 0 | 0 |
| 16 | PASS | 0 | 0 |
| 17 | PASS | 0 | 0 |
| 18 | FAIL | 0 | 0 |
| 19 | FAIL | 0 | 0 |
| 20 | PASS | 0 | 0 |


8/20, 0 drops, 0 retries. `/home/kelga/robotics/logs/gate2_sprint8_phase2/000005242880`.

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-183606-roll_stage3e_15m/checkpoints/000005242880`

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| TurnU execution timeout | 4 | 33.3% | 1, 5, 6, 15 |
| Detent slip (>= 45 deg or wrong detent) | 3 | 25.0% | 4, 13, 19 |
| Roll execution timeout | 3 | 25.0% | 7, 8, 14 |
| Yaw timeout in rear palm (x < 64 mm) | 2 | 16.7% | 12, 18 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 16/21 | Move 17 D | `yaw yaw yaw roll` | TurnU execution timeout | 29.9 deg | cube=[0.0838, -0.0039, 0.0286] — [Move 17 D] TURN U TIMEOUT at turn 1/3 (ang=37.0 deg, cube=[0.0838, -0.0039, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 4 | 1/21 | Move 2 U2 | `yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 46.7 deg | last_rel_mm=[-12.5, 2.2, -16.4] — [Move 2 U2] Layer left its detent during roll: 46.7 deg |
| 5 | 3/21 | Move 4 R | `yaw yaw roll` | TurnU execution timeout | 40.0 deg | cube=[0.0875, -0.0053, 0.0286] — [Move 4 R] TURN U TIMEOUT at turn 2/3 (ang=90.0 deg, cube=[0.0875, -0.0053, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 6 | 21/22 | Move 22 U | `yaw yaw roll` | TurnU execution timeout | 30.2 deg | cube=[0.0834, -0.008, 0.0286] — [Move 22 U] TURN U TIMEOUT at turn 1/3 (ang=43.3 deg, cube=[0.0834, -0.008, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 7 | 1/21 | Move 2 L2 | `yaw roll` | Roll execution timeout | 31.4 deg | cube=[0.0958, -0.0099, 0.0284] — [Move 2 L2] ROLL TIMEOUT (closest error=91.2 deg, peak layer twist=31.4 deg, cube=[0.0958, -0.0099, 0.0284] m, hinge=+26.7 deg) |
| 8 | 5/19 | Move 6 U | `yaw roll` | Roll execution timeout | 39.6 deg | cube=[0.1108, -0.0358, 0.0313] — [Move 6 U] ROLL TIMEOUT (closest error=74.6 deg, peak layer twist=12.7 deg, cube=[0.1108, -0.0358, 0.0313] m, hinge=+3.6 deg) |
| 12 | 3/21 | Move 4 F' | `yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 21.5 deg | cube=[0.0501, 0.0064, 0.0286] — [Move 4 F'] YAW TIMEOUT (closest error=99.1 deg, peak layer twist=21.5 deg, cube=[0.0501, 0.0064, 0.0286] m, hinge=+0.0 deg) |
| 13 | 18/20 | Move 19 U2 | `yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 45.2 deg | last_rel_mm=[-22.6, 5.7, -16.8] — [Move 19 U2] Layer left its detent during roll: 45.2 deg |
| 14 | 6/17 | Move 7 R | `roll` | Roll execution timeout | 40.1 deg | cube=[0.0921, -0.0053, 0.0286] — [Move 7 R] ROLL TIMEOUT (closest error=46.4 deg, peak layer twist=40.1 deg, cube=[0.0921, -0.0053, 0.0286] m, hinge=+6.1 deg) |
| 15 | 1/20 | Move 2 B' | `yaw yaw yaw roll` | TurnU execution timeout | 27.3 deg | cube=[0.0877, -0.0031, 0.0286] — [Move 2 B'] TURN U TIMEOUT at turn 1/1 (ang=87.2 deg, cube=[0.0877, -0.0031, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 18 | 3/21 | Move 4 R | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 30.9 deg | cube=[0.048, 0.0082, 0.0286] — [Move 4 R] YAW TIMEOUT (closest error=100.1 deg, peak layer twist=23.3 deg, cube=[0.048, 0.0082, 0.0286] m, hinge=-0.8 deg) |
| 19 | 4/22 | Move 5 F' | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 48.9 deg | last_rel_mm=[-4.9, 3.0, -15.9] — [Move 5 F'] Layer left its detent during yaw: 48.9 deg |

| Seed | Status | Drops | Retries |
|---:|---|---:|---:|
| 1 | FAIL | 0 | 0 |
| 2 | PASS | 0 | 0 |
| 3 | PASS | 0 | 0 |
| 4 | FAIL | 0 | 0 |
| 5 | FAIL | 0 | 0 |
| 6 | FAIL | 0 | 0 |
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
| 17 | PASS | 0 | 0 |
| 18 | FAIL | 0 | 0 |
| 19 | FAIL | 0 | 0 |
| 20 | PASS | 0 | 0 |


## Sprint 8 Exit Summary

- **New Best Composed 20-Seed Stress Score:** **13/20 (65.0%), 0 drops, 0 retries** (`logs/gate2_sprint8_v2_roll1/taxonomy_report.md`) — up from the prior `11/20` incumbent with zero regressions across all 11 baseline passing seeds (`Roll 1` + `--turnu-roll360-recovery on`, curing Seeds 4 and 18 via `roll × 4` forward-walk & post-TurnU square-up).
  - Stack:
    - TurnU: `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
    - Yaw: `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
    - Roll: `/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`
- **Remaining 7 Failures in Best 13/20 Panel (`logs/gate2_sprint8_v2_roll1/`):**
  - Roll detent slips (`45.3°`, `45.6°`, `45.9°`): 3/7 (Seeds 13, 14, 15)
  - Rear-palm Yaw timeouts (`50.5 mm`, `51.4 mm`): 2/7 (Seeds 12, 19)
  - TurnU timeout (`x=83.3 mm`, `ang=45.5°`): 1/7 (Seed 1)
  - Roll timeout (`y=-40.3 mm`): 1/7 (Seed 6)
- **Phase 2 (`roll_stage3e_15m`, 15.73M steps, `slice_twist=-27.5`, `lr=8e-5`):** Cleared the isolated delayed Warp gate across all 3 checkpoints (best: `000015728640` with `127/128`, `0 drops`, `29.34°` peak twist), but composed 20-seed stress scored `11/20` (`000015728640`) and `8/20` (`000005242880`), both `0 drops`, `0 retries` — below the Phase 2 stop threshold (`< 15/20`).
- **Phases 3–6:** Remain `NOT_STARTED` (stopped cleanly per the `< 15/20` Phase 2 stop rule; no checkpoints promoted, no production `.npz` export or official SIL run, no `git commit`).
