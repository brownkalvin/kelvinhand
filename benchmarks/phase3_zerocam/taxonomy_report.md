# Phase 3 Zero-Camera Realistic 50-Seed Benchmark Audit

## Summary Metrics
- **Total Seeds**: 50
- **PASS / FAIL**: 12 PASS / 38 FAIL (24.0%)
- **Exit Gate (>= 80% / >= 40/50)**: FAIL
- **Cube Drop Events**: 0 (seeds: None)
- **Sim Time (PASS)**: mean=145.38s | median=143.10s | min=123.20s | max=169.20s
- **Kociemba Moves (PASS)**: mean=20.9 | min=20 | max=22
- **Peak Layer Twist (PASS)**: mean=32.7 deg | max=36.7 deg
- **Peak Layer Twist (ALL)**: mean=30.6 deg | max=47.6 deg

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Yaw execution timeout | 26 | 68.4% | 1, 2, 10, 14, 16, 17, 18, 20, 23, 26, 27, 30, 32, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 50 |
| Detent slip (>= 45 deg or wrong detent) | 12 | 31.6% | 4, 8, 11, 13, 15, 19, 21, 22, 24, 25, 28, 29 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 14/21 | Move 15 R2 | `yaw yaw yaw roll` | Yaw execution timeout | 36.8 deg | cube=[0.0546, 0.0064, 0.0286] — [Move 15 R2] YAW TIMEOUT (closest error=17.3 deg; peak layer twist=10.4 deg; cube=[0.0546; 0.0064; 0.0286] m; hinge=-0.2 deg) |
| 2 | 7/21 | Move 8 R2 | `yaw yaw yaw roll` | Yaw execution timeout | 28.7 deg | cube=[0.0594, 0.0149, 0.0286] — [Move 8 R2] YAW TIMEOUT (closest error=99.3 deg; peak layer twist=4.4 deg; cube=[0.0594; 0.0149; 0.0286] m; hinge=+0.0 deg) |
| 4 | 3/21 | Move 4 L' | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 30.7 deg | last_rel_mm=[-1.1, 2.8, -13.0] — [Move 4 L'] Layer passed the intended detent: 145.3 deg for target 90 deg |
| 8 | 15/19 | Move 16 U | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 47.6 deg | last_rel_mm=[-1.2, 3.2, -13.5] — [Move 16 U] Layer left its detent during yaw: 47.6 deg |
| 10 | 2/20 | Move 3 L2 | `yaw yaw yaw roll` | Yaw execution timeout | 24.8 deg | cube=[0.0598, 0.0158, 0.0286] — [Move 3 L2] YAW TIMEOUT (closest error=102.2 deg; peak layer twist=4.2 deg; cube=[0.0598; 0.0158; 0.0286] m; hinge=+0.0 deg) |
| 11 | 0/21 | Move 1 R' | `roll` | Detent slip (>= 45 deg or wrong detent) | 25.1 deg | last_rel_mm=[-0.1, 1.6, -11.8] — [Move 1 R'] Layer passed the intended detent: 138.6 deg for target 90 deg |
| 13 | 10/20 | Move 11 D' | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.5 deg | last_rel_mm=[-21.0, 0.4, -16.5] — [Move 11 D'] Layer left its detent during roll: 45.5 deg |
| 14 | 10/17 | Move 11 U2 | `yaw yaw roll` | Yaw execution timeout | 33.3 deg | cube=[0.0595, 0.0164, 0.0286] — [Move 11 U2] YAW TIMEOUT (closest error=103.2 deg; peak layer twist=4.9 deg; cube=[0.0595; 0.0164; 0.0286] m; hinge=+0.0 deg) |
| 15 | 16/20 | Move 17 D' | `yaw roll` | Detent slip (>= 45 deg or wrong detent) | 34.6 deg | last_rel_mm=[-0.6, 3.8, -12.9] — [Move 17 D'] Layer passed the intended detent: 136.4 deg for target 90 deg |
| 16 | 4/21 | Move 5 D' | `yaw yaw yaw roll` | Yaw execution timeout | 28.7 deg | cube=[0.0594, 0.016, 0.0286] — [Move 5 D'] YAW TIMEOUT (closest error=105.8 deg; peak layer twist=3.8 deg; cube=[0.0594; 0.016; 0.0286] m; hinge=+0.0 deg) |
| 17 | 5/20 | Move 6 B' | `yaw yaw roll` | Yaw execution timeout | 26.2 deg | cube=[0.0601, 0.0149, 0.0286] — [Move 6 B'] YAW TIMEOUT (closest error=104.6 deg; peak layer twist=4.1 deg; cube=[0.0601; 0.0149; 0.0286] m; hinge=+0.0 deg) |
| 18 | 19/21 | Move 20 R2 | `yaw yaw yaw roll` | Yaw execution timeout | 30.0 deg | cube=[0.0602, 0.0142, 0.0286] — [Move 20 R2] YAW TIMEOUT (closest error=98.6 deg; peak layer twist=3.9 deg; cube=[0.0602; 0.0142; 0.0286] m; hinge=+0.0 deg) |
| 19 | 1/22 | Move 2 D' | `roll roll` | Detent slip (>= 45 deg or wrong detent) | 31.9 deg | last_rel_mm=[-1.7, 2.8, -13.5] — [Move 2 D'] Layer passed the intended detent: 136.4 deg for target 90 deg |
| 20 | 12/21 | Move 13 L2 | `yaw roll` | Yaw execution timeout | 30.6 deg | cube=[0.0548, 0.0062, 0.0286] — [Move 13 L2] YAW TIMEOUT (closest error=15.0 deg; peak layer twist=9.8 deg; cube=[0.0548; 0.0062; 0.0286] m; hinge=+0.7 deg) |
| 21 | 13/21 | Move 14 U' | `roll` | Detent slip (>= 45 deg or wrong detent) | 29.4 deg | last_rel_mm=[-1.6, 2.3, -13.2] — [Move 14 U'] Layer passed the intended detent: 138.9 deg for target 90 deg |
| 22 | 14/21 | Move 15 U2 | `roll` | Detent slip (>= 45 deg or wrong detent) | 30.8 deg | last_rel_mm=[-0.7, 2.9, -12.2] — [Move 15 U2] Layer passed the intended detent: 227.9 deg for target 180 deg |
| 23 | 1/21 | Move 2 B' | `yaw yaw yaw roll` | Yaw execution timeout | 20.7 deg | cube=[0.0598, 0.0144, 0.0286] — [Move 2 B'] YAW TIMEOUT (closest error=97.9 deg; peak layer twist=4.4 deg; cube=[0.0598; 0.0144; 0.0286] m; hinge=+0.0 deg) |
| 24 | 1/22 | Move 2 R2 | `roll` | Detent slip (>= 45 deg or wrong detent) | 29.7 deg | last_rel_mm=[-1.3, 2.3, -12.6] — [Move 2 R2] Layer passed the intended detent: 138.3 deg for target 90 deg |
| 25 | 6/22 | Move 7 B | `roll` | Detent slip (>= 45 deg or wrong detent) | 30.0 deg | last_rel_mm=[-1.4, 3.0, -12.6] — [Move 7 B] Layer passed the intended detent: 137.2 deg for target 90 deg |
| 26 | 16/20 | Move 17 F2 | `yaw yaw roll` | Yaw execution timeout | 28.7 deg | cube=[0.0597, 0.0143, 0.0286] — [Move 17 F2] YAW TIMEOUT (closest error=101.0 deg; peak layer twist=4.1 deg; cube=[0.0597; 0.0143; 0.0286] m; hinge=+0.0 deg) |
| 27 | 3/21 | Move 4 B2 | `yaw yaw yaw roll` | Yaw execution timeout | 28.9 deg | cube=[0.0588, 0.0147, 0.0286] — [Move 4 B2] YAW TIMEOUT (closest error=103.4 deg; peak layer twist=4.2 deg; cube=[0.0588; 0.0147; 0.0286] m; hinge=+0.0 deg) |
| 28 | 0/21 | Move 1 R' | `roll` | Detent slip (>= 45 deg or wrong detent) | 24.3 deg | last_rel_mm=[-0.8, 1.9, -12.5] — [Move 1 R'] Layer passed the intended detent: 138.5 deg for target 90 deg |
| 29 | 6/20 | Move 7 B' | `yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 32.4 deg | last_rel_mm=[0.2, 3.6, -13.4] — [Move 7 B'] Layer passed the intended detent: 136.9 deg for target 90 deg |
| 30 | 20/21 | Move 21 R2 | `yaw yaw yaw roll` | Yaw execution timeout | 31.5 deg | cube=[0.0595, 0.0142, 0.0286] — [Move 21 R2] YAW TIMEOUT (closest error=98.4 deg; peak layer twist=4.3 deg; cube=[0.0595; 0.0142; 0.0286] m; hinge=+0.0 deg) |
| 32 | 6/20 | Move 7 D' | `yaw yaw yaw roll` | Yaw execution timeout | 28.1 deg | cube=[0.0551, 0.0065, 0.0286] — [Move 7 D'] YAW TIMEOUT (closest error=13.6 deg; peak layer twist=9.0 deg; cube=[0.0551; 0.0065; 0.0286] m; hinge=+0.2 deg) |
| 35 | 8/22 | Move 9 U' | `yaw yaw yaw roll` | Yaw execution timeout | 29.6 deg | cube=[0.0523, 0.0077, 0.0285] — [Move 9 U'] YAW TIMEOUT (closest error=14.4 deg; peak layer twist=12.7 deg; cube=[0.0523; 0.0077; 0.0285] m; hinge=+0.1 deg) |
| 36 | 18/21 | Move 19 F2 | `yaw yaw yaw roll` | Yaw execution timeout | 31.3 deg | cube=[0.0596, 0.014, 0.0286] — [Move 19 F2] YAW TIMEOUT (closest error=99.6 deg; peak layer twist=4.6 deg; cube=[0.0596; 0.014; 0.0286] m; hinge=+0.0 deg) |
| 37 | 18/20 | Move 19 L2 | `yaw yaw roll` | Yaw execution timeout | 30.2 deg | cube=[0.0598, 0.0146, 0.0286] — [Move 19 L2] YAW TIMEOUT (closest error=98.6 deg; peak layer twist=4.8 deg; cube=[0.0598; 0.0146; 0.0286] m; hinge=+0.0 deg) |
| 38 | 0/21 | Move 1 B | `yaw yaw yaw roll` | Yaw execution timeout | 9.3 deg | cube=[0.0551, 0.0061, 0.0286] — [Move 1 B] YAW TIMEOUT (closest error=20.4 deg; peak layer twist=9.3 deg; cube=[0.0551; 0.0061; 0.0286] m; hinge=+0.4 deg) |
| 39 | 14/21 | Move 15 R2 | `yaw yaw yaw roll` | Yaw execution timeout | 29.8 deg | cube=[0.0525, 0.0179, 0.0286] — [Move 15 R2] YAW TIMEOUT (closest error=100.4 deg; peak layer twist=5.0 deg; cube=[0.0525; 0.0179; 0.0286] m; hinge=+0.0 deg) |
| 40 | 6/16 | Move 7 F | `yaw yaw yaw roll` | Yaw execution timeout | 27.2 deg | cube=[0.0601, 0.0159, 0.0286] — [Move 7 F] YAW TIMEOUT (closest error=98.1 deg; peak layer twist=4.5 deg; cube=[0.0601; 0.0159; 0.0286] m; hinge=+0.0 deg) |
| 41 | 9/21 | Move 10 B2 | `yaw yaw roll` | Yaw execution timeout | 34.4 deg | cube=[0.0551, 0.0063, 0.0286] — [Move 10 B2] YAW TIMEOUT (closest error=19.2 deg; peak layer twist=21.3 deg; cube=[0.0551; 0.0063; 0.0286] m; hinge=-0.2 deg) |
| 42 | 4/19 | Move 5 R' | `yaw yaw roll` | Yaw execution timeout | 26.1 deg | cube=[0.0547, 0.006, 0.0285] — [Move 5 R'] YAW TIMEOUT (closest error=17.8 deg; peak layer twist=14.4 deg; cube=[0.0547; 0.006; 0.0285] m; hinge=+0.1 deg) |
| 43 | 5/21 | Move 6 B' | `yaw yaw yaw roll` | Yaw execution timeout | 30.8 deg | cube=[0.0554, 0.0061, 0.0286] — [Move 6 B'] YAW TIMEOUT (closest error=20.4 deg; peak layer twist=12.4 deg; cube=[0.0554; 0.0061; 0.0286] m; hinge=+0.5 deg) |
| 44 | 18/22 | Move 19 B2 | `yaw yaw yaw roll` | Yaw execution timeout | 34.5 deg | cube=[0.0599, 0.0159, 0.0286] — [Move 19 B2] YAW TIMEOUT (closest error=99.8 deg; peak layer twist=4.2 deg; cube=[0.0599; 0.0159; 0.0286] m; hinge=+0.0 deg) |
| 46 | 9/21 | Move 10 D | `yaw yaw yaw roll` | Yaw execution timeout | 26.7 deg | cube=[0.06, 0.0148, 0.0286] — [Move 10 D] YAW TIMEOUT (closest error=103.4 deg; peak layer twist=4.2 deg; cube=[0.06; 0.0148; 0.0286] m; hinge=+0.0 deg) |
| 47 | 3/20 | Move 4 R' | `yaw yaw yaw roll` | Yaw execution timeout | 25.8 deg | cube=[0.0551, 0.0057, 0.0286] — [Move 4 R'] YAW TIMEOUT (closest error=22.0 deg; peak layer twist=11.8 deg; cube=[0.0551; 0.0057; 0.0286] m; hinge=+0.5 deg) |
| 50 | 5/21 | Move 6 U' | `yaw yaw yaw roll` | Yaw execution timeout | 30.6 deg | cube=[0.0597, 0.016, 0.0286] — [Move 6 U'] YAW TIMEOUT (closest error=106.2 deg; peak layer twist=2.7 deg; cube=[0.0597; 0.016; 0.0286] m; hinge=+0.0 deg) |

## 3-Way Head-to-Head Comparison (Phase 2 vs Phase 3 Zero-Camera)

All three 50-seed realistic physics benchmarks share the same locked-in `FlipYawReal` (`000026214400`) and `TurnUReal` (`000026214400`, 54-dim) checkpoints and identical 50 scrambles (`1,032` total Kociemba moves).

| Metric | Phase 2 Unmodified (`phase2_realistic_50`) | Phase 2 Handoff-Tuned (`phase2_realistic_50_tuned`) | Phase 3 Zero-Camera (`phase3_zerocam_50`) |
|---|---|---|---|
| **Roll Policy** | 67-dim Teacher `Roll90Real` (`000013107200`) | 67-dim Teacher `Roll90Real` (`000013107200`) + tuned handoff | 54-dim Zero-Cam `Roll90ZeroCam` (`000007864320`, 10 Hz ±3° BLE gyro) |
| **PASS / FAIL (Solve Rate)** | 0 / 50 (**0.0%**) | 3 / 50 (**6.0%**) | 12 / 50 (**24.0%**) |
| **Passing Seeds** | None | 9, 14, 15 | 3, 5, 6, 7, 9, 12, 31, 33, 34, 45, 48, 49 |
| **Total Moves Verified** | 153 / 1,032 (14.8%) | 459 / 1,032 (44.5%) | **572 / 1,032 (55.4%)** |
| **Moves Verified / Seed (All 50)** | mean 3.06 \| median 3.0 | mean 9.18 \| median 7.5 | **mean 11.44 \| median 11.0** |
| **Sim Time on PASS Seeds** | N/A | mean 179.43s \| median 185.60s | **mean 145.38s \| median 143.10s** (min 123.20s, max 169.20s) |
| **Cube Drop Events** | 0 | 0 | **0** |
| **Peak Layer Twist (All 50)** | mean 33.2° \| max 61.0° | mean 34.0° \| max 58.1° | **mean 30.6° \| max 47.6°** |
| **Peak Layer Twist (PASS)** | N/A | mean 32.4° \| max 32.7° | mean 32.7° \| max 36.7° |
| **Roll Calls & Success Rate** | 184 / 189 (97.35%) | 501 / 513 (97.66%) | **617 / 618 (99.84%)** |
| **Yaw Calls & Success Rate** | 192 / 202 (95.05%) | 619 / 637 (97.17%) | 707 / 734 (96.32%) |
| **TurnU Calls & Success Rate** *(excl. pre-TurnU handoff rejects)* | 153 / 165 (92.73%) *(153/188 = 81.38% incl. rejects)* | 459 / 475 (96.63%) *(459/476 = 96.43% incl. rejects)* | **572 / 582 (98.28%)** *(0 handoff rejects)* |
| **Roll Failures (Timeout / Detent Slip)** | 5 (2 / 3) | 12 (8 / 4) | **1 (0 / 1)** |
| **Yaw Failures (Timeout / Detent Slip)** | 10 (10 / 0) | 18 (16 / 2) | 27 (26 / 1) |
| **TurnU Failures (Handoff / Timeout / Overshoot)** | 35 (23 / 11 / 1) | 17 (1 / 15 / 1) | 10 (0 / 0 / 10) |

### Section 4 Overhead Webcam Fallback Gate Check
- **Fallback Criterion**: Trigger overhead webcam fallback if zero-camera solve rate drops by **>10%** relative to Workstream A.
- **Result**: **NOT TRIGGERED (PASS)**. `phase3_zerocam_50` achieved **24.0% (12/50)**, outperforming both Workstream A runs by **+24.0 percentage points** vs `phase2_realistic_50` (0.0%) and **+18.0 percentage points** vs `phase2_realistic_50_tuned` (6.0%). No overhead camera is required for Roll90.

### Phase 3 Zero-Camera Per-Primitive Failure Attribution (38 Failures Total)
Parsing `seed_1.log`..`seed_50.log` yields an exact 1-to-1 attribution of all 38 failed seeds:
1. **`Roll90ZeroCam` (54-dim zero-camera)**: **1 / 38 failures (2.6%)** — **0** Roll timeouts, **1** Roll detent slip (Seed 13: `Layer left its detent during roll: 45.5 deg`, 0.5° over the 45° limit). Across all 50 seeds, `Roll90ZeroCam` succeeded on **617 / 618** attempted calls (**99.84%**), eliminating all 8 Roll timeouts and all pre-TurnU off-seat/handoff rejections seen in Phase 2.
2. **Locked-in `FlipYawReal` (unchanged)**: **27 / 38 failures (71.1%)** — **26** Yaw execution timeouts (Seeds 1, 2, 10, 14, 16, 17, 18, 20, 23, 26, 27, 30, 32, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 50) + **1** Yaw detent slip (Seed 8: `Layer left its detent during yaw: 47.6 deg`).
3. **Locked-in `TurnUReal` (unchanged)**: **10 / 38 failures (26.3%)** — **0** off-seat/handoff rejections, **0** TurnU timeouts, and **10** TurnU detent overshoots (`Layer passed the intended detent`, Seeds 4, 11, 15, 19, 21, 22, 24, 25, 28, 29).

In total, **37 / 38 (97.4%)** of remaining failures in `phase3_zerocam_50` are caused by the locked-in `FlipYawReal` (27) and `TurnUReal` (10) policies rather than `Roll90ZeroCam` (1).
