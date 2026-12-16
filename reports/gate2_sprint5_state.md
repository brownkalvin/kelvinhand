# Gate 2 Sprint 5

| Phase | Status |
|---|---|
| 1 · Supervisor upgrades | FAILED |
| 2 · Conditional final polish | SKIPPED |
| 3 · Full exit gates and promotion | NOT_STARTED |
| 4 · Production NumPy export | NOT_STARTED |
| 5 · Official SIL | NOT_STARTED |
| 6 · Final report and archival | NOT_STARTED |

## Phase 1 resume

Run on the host CPU so Orbax can restore the checkpoints. Existing completed seed rows are reused.

```bash
cd /home/kelga/robotics
./rl_env/bin/python -u run_gate2_sprint5.py phase1 > logs/gate2_sprint5_phase1_driver.log 2>&1
```

Incumbent checkpoint paths in TurnU, Yaw, Roll order:

- `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- `/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`

Prior score was 11/20 with zero drops and retries. Both features are ablatable via `--turnu-yaw-reseat off` and `--limit-yaw-routes off`. The controller commits completed quarter-turn stickers before Yaw reindexes the frame and preserves the magnetic-detent residual. The geometry check covered all six face normals and every enumerated route with at most one Yaw. The example Roll–Yaw–Roll–Roll does not raise the legacy B-route normal under the actual solver matrices. The search found Yaw–Roll–Roll–Roll for B and Roll–Roll–Roll for L. If a lateral correction runs, the controller recomputes the route to the requested face from the resulting sticker frame.

## phase1 result

10/20, 0 drops, 0 retries. Taxonomy `/home/kelga/robotics/logs/gate2_sprint5_phase1/taxonomy_report.md`.

| Seed | Status | Drops | Retries | Terminal failure |
|---:|---|---:|---:|---|
| 1 | FAIL | 0 | 0 | [Move 9 R'] TURN U TIMEOUT at turn 1/1 (ang=36.5 deg, cube=[0.0877, 0.0026, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 2 | PASS | 0 | 0 |  |
| 3 | PASS | 0 | 0 |  |
| 4 | FAIL | 0 | 0 | [Move 5 D] YAW TIMEOUT (closest error=107.5 deg, peak layer twist=24.3 deg, cube=[0.0504, 0.0062, 0.0286] m, hinge=-0.0 deg) |
| 5 | PASS | 0 | 0 |  |
| 6 | PASS | 0 | 0 |  |
| 7 | FAIL | 0 | 0 | [Move 15 B2] Layer left its detent during yaw: 51.8 deg |
| 8 | FAIL | 0 | 0 | [Move 11 F] TURN U TIMEOUT at turn 2/3 (ang=90.2 deg, cube=[0.0849, 0.0031, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 9 | PASS | 0 | 0 |  |
| 10 | PASS | 0 | 0 |  |
| 11 | PASS | 0 | 0 |  |
| 12 | FAIL | 0 | 0 | [Move 6 U'] Layer left its detent during roll: 46.9 deg |
| 13 | FAIL | 0 | 0 | [Move 2 L'] TURN U TIMEOUT at turn 1/1 (ang=-0.0 deg, cube=[0.0829, 0.0028, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 14 | FAIL | 0 | 0 | [Move 5 L2] Cube lost its settled top-face pose during TurnU |
| 15 | FAIL | 0 | 0 | [Move 5 R] Layer passed the intended detent: 37.9 deg for target 180 deg |
| 16 | PASS | 0 | 0 |  |
| 17 | PASS | 0 | 0 |  |
| 18 | FAIL | 0 | 0 | [Move 5 U] TURN U TIMEOUT at turn 2/3 (ang=88.0 deg, cube=[0.0863, 0.0056, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 19 | FAIL | 0 | 0 | [Move 3 L] TURN U TIMEOUT at turn 2/3 (ang=89.8 deg, cube=[0.0658, 0.0095, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 20 | PASS | 0 | 0 |  |


The combined Phase 1 result was below the 13–16 seed fallback band. No training was launched. Run the two requested flag ablations to separate the effects of route changes and active re-seating.

```bash
cd /home/kelga/robotics
./rl_env/bin/python -u run_gate2_sprint5.py reseat
./rl_env/bin/python -u run_gate2_sprint5.py route
```

## reseat result

11/20, 0 drops, 0 retries. Taxonomy `/home/kelga/robotics/logs/gate2_sprint5_reseat/taxonomy_report.md`.

| Seed | Status | Drops | Retries | Terminal failure |
|---:|---|---:|---:|---|
| 1 | FAIL | 0 | 0 | [Move 12 U] TURN U TIMEOUT at turn 3/3 (ang=180.0 deg, cube=[0.0689, 0.01, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 2 | PASS | 0 | 0 |  |
| 3 | PASS | 0 | 0 |  |
| 4 | FAIL | 0 | 0 | [Move 8 R] YAW TIMEOUT (closest error=109.8 deg, peak layer twist=24.7 deg, cube=[0.0518, 0.0053, 0.0286] m, hinge=+0.0 deg) |
| 5 | PASS | 0 | 0 |  |
| 6 | FAIL | 0 | 0 | [Move 4 U] ROLL TIMEOUT (closest error=72.8 deg, peak layer twist=15.0 deg, cube=[0.1072, -0.0403, 0.0271] m, hinge=-2.4 deg) |
| 7 | PASS | 0 | 0 |  |
| 8 | PASS | 0 | 0 |  |
| 9 | PASS | 0 | 0 |  |
| 10 | PASS | 0 | 0 |  |
| 11 | PASS | 0 | 0 |  |
| 12 | FAIL | 0 | 0 | [Move 8 L] YAW TIMEOUT (closest error=99.9 deg, peak layer twist=19.7 deg, cube=[0.0505, 0.0063, 0.0286] m, hinge=-1.2 deg) |
| 13 | FAIL | 0 | 0 | [Move 4 D] Layer left its detent during roll: 45.6 deg |
| 14 | FAIL | 0 | 0 | [Move 5 L2] Layer left its detent during roll: 45.9 deg |
| 15 | FAIL | 0 | 0 | [Move 3 D] YAW TIMEOUT (closest error=108.6 deg, peak layer twist=22.5 deg, cube=[0.0512, 0.0057, 0.0286] m, hinge=+0.3 deg) |
| 16 | PASS | 0 | 0 |  |
| 17 | PASS | 0 | 0 |  |
| 18 | FAIL | 0 | 0 | [Move 6 L] YAW TIMEOUT (closest error=114.5 deg, peak layer twist=14.5 deg, cube=[0.0505, 0.0061, 0.0286] m, hinge=+0.1 deg) |
| 19 | FAIL | 0 | 0 | [Move 3 L] TURN U TIMEOUT at turn 2/3 (ang=89.8 deg, cube=[0.0658, 0.0095, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 20 | PASS | 0 | 0 |  |

## route result

10/20, 0 drops, 0 retries. Taxonomy `/home/kelga/robotics/logs/gate2_sprint5_route/taxonomy_report.md`.

| Seed | Status | Drops | Retries | Terminal failure |
|---:|---|---:|---:|---|
| 1 | FAIL | 0 | 0 | [Move 9 R'] TURN U TIMEOUT at turn 1/1 (ang=36.5 deg, cube=[0.0877, 0.0026, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 2 | PASS | 0 | 0 |  |
| 3 | PASS | 0 | 0 |  |
| 4 | FAIL | 0 | 0 | [Move 5 D] TURN U TIMEOUT at turn 3/3 (ang=180.0 deg, cube=[0.0669, 0.0093, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 5 | PASS | 0 | 0 |  |
| 6 | PASS | 0 | 0 |  |
| 7 | FAIL | 0 | 0 | [Move 15 B2] Layer left its detent during yaw: 51.8 deg |
| 8 | FAIL | 0 | 0 | [Move 11 F] TURN U TIMEOUT at turn 2/3 (ang=90.2 deg, cube=[0.0849, 0.0031, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 9 | PASS | 0 | 0 |  |
| 10 | PASS | 0 | 0 |  |
| 11 | PASS | 0 | 0 |  |
| 12 | FAIL | 0 | 0 | [Move 6 U'] Layer left its detent during roll: 46.9 deg |
| 13 | FAIL | 0 | 0 | [Move 2 L'] TURN U TIMEOUT at turn 1/1 (ang=-0.0 deg, cube=[0.0829, 0.0028, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 14 | FAIL | 0 | 0 | [Move 5 L2] Cube lost its settled top-face pose during TurnU |
| 15 | FAIL | 0 | 0 | [Move 5 R] Layer passed the intended detent: 37.9 deg for target 180 deg |
| 16 | PASS | 0 | 0 |  |
| 17 | PASS | 0 | 0 |  |
| 18 | FAIL | 0 | 0 | [Move 5 U] TURN U TIMEOUT at turn 2/3 (ang=88.0 deg, cube=[0.0863, 0.0056, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 19 | FAIL | 0 | 0 | [Move 3 L] TURN U TIMEOUT at turn 2/3 (ang=89.8 deg, cube=[0.0658, 0.0095, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 20 | PASS | 0 | 0 |  |

## Sprint 5 exit

All three runs recorded zero drops and retries. The combined upgrades scored 10/20 and both ablations stayed below the 13–16 fallback band. Phase 2 was skipped. The full exit gates, official production export, SIL, and archival remain NOT_STARTED. The incumbent remains 11/20 and is reproducible by setting both supervisor flags to off.

| Panel | Solved | Gains vs. incumbent | Losses vs. incumbent |
|---|---:|---|---|
| Both upgrades | 10/20 | [6] | [7, 8] |
| Active re-seat only | 11/20 | [] | [] |
| Route and lateral guard only | 10/20 | [6] | [7, 8] |

### Combined Phase 1 failure taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| TurnU execution timeout | 5 | 50.0% | 1, 8, 13, 18, 19 |
| Detent slip (>= 45 deg or wrong detent) | 2 | 20.0% | 7, 12 |
| Yaw timeout in rear palm (x < 64 mm) | 1 | 10.0% | 4 |
| Off-seat / TurnU handoff rejection | 1 | 10.0% | 14 |
| TurnU detent crossing | 1 | 10.0% | 15 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 8/21 | Move 9 R' | `roll` | TurnU execution timeout | 22.8 deg | cube=[0.0877, 0.0026, 0.0286] — [Move 9 R'] TURN U TIMEOUT at turn 1/1 (ang=36.5 deg, cube=[0.0877, 0.0026, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 4 | 4/21 | Move 5 D | `yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 26.7 deg | cube=[0.0504, 0.0062, 0.0286] — [Move 5 D] YAW TIMEOUT (closest error=107.5 deg, peak layer twist=24.3 deg, cube=[0.0504, 0.0062, 0.0286] m, hinge=-0.0 deg) |
| 7 | 14/21 | Move 15 B2 | `yaw roll` | Detent slip (>= 45 deg or wrong detent) | 51.8 deg | last_rel_mm=[1.4, 3.1, -16.1] — [Move 15 B2] Layer left its detent during yaw: 51.8 deg |
| 8 | 10/19 | Move 11 F | `roll` | TurnU execution timeout | 33.6 deg | cube=[0.0849, 0.0031, 0.0286] — [Move 11 F] TURN U TIMEOUT at turn 2/3 (ang=90.2 deg, cube=[0.0849, 0.0031, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 12 | 5/21 | Move 6 U' | `yaw roll roll roll` | Detent slip (>= 45 deg or wrong detent) | 46.9 deg | last_rel_mm=[-19.1, 3.8, -16.4] — [Move 6 U'] Layer left its detent during roll: 46.9 deg |
| 13 | 1/20 | Move 2 L' | `roll roll roll` | TurnU execution timeout | 20.9 deg | cube=[0.0829, 0.0028, 0.0286] — [Move 2 L'] TURN U TIMEOUT at turn 1/1 (ang=-0.0 deg, cube=[0.0829, 0.0028, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 14 | 4/17 | Move 5 L2 | `roll roll roll` | Off-seat / TurnU handoff rejection | 23.5 deg | last_rel_mm=[-3.0, 3.8, -16.0] — [Move 5 L2] Cube lost its settled top-face pose during TurnU |
| 15 | 4/20 | Move 5 R | `yaw roll roll roll` | TurnU detent crossing | 28.9 deg | last_rel_mm=[2.1, 2.7, -16.1] — [Move 5 R] Layer passed the intended detent: 37.9 deg for target 180 deg |
| 18 | 4/21 | Move 5 U | `roll roll roll` | TurnU execution timeout | 19.2 deg | cube=[0.0863, 0.0056, 0.0286] — [Move 5 U] TURN U TIMEOUT at turn 2/3 (ang=88.0 deg, cube=[0.0863, 0.0056, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 19 | 2/22 | Move 3 L | `roll` | TurnU execution timeout | 28.9 deg | cube=[0.0658, 0.0095, 0.0286] — [Move 3 L] TURN U TIMEOUT at turn 2/3 (ang=89.8 deg, cube=[0.0658, 0.0095, 0.0286], palm=[0.095, 0.0, 0.045]) |

## Resume evidence

Read the saved results before defining any new recovery scope.

```bash
cd /home/kelga/robotics
cat logs/gate2_sprint5_{phase1,reseat,route}/sprint5_result.json
```

