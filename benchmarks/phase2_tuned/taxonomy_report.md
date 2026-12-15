# Phase 2 Tuned Open-Loop Handoff Realistic 50-Seed Benchmark Audit

## Summary Metrics
- **Total Seeds**: 50
- **PASS / FAIL**: 3 PASS / 47 FAIL (6.0%)
- **Exit Gate (>= 80% / >= 40/50)**: FAIL
- **Cube Drop Events**: 0 (seeds: None)
- **Sim Time (PASS)**: mean=179.43s | median=185.60s | min=157.50s | max=195.20s
- **Kociemba Moves (PASS)**: mean=19.0 | min=17 | max=20
- **Peak Layer Twist (PASS)**: mean=32.4 deg | max=32.7 deg
- **Peak Layer Twist (ALL)**: mean=34.0 deg | max=58.1 deg

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Yaw execution timeout | 16 | 34.0% | 3, 4, 6, 11, 12, 13, 19, 25, 26, 27, 29, 34, 37, 42, 46, 48 |
| TurnU execution timeout | 15 | 31.9% | 2, 5, 8, 10, 16, 17, 18, 21, 31, 36, 38, 39, 44, 47, 50 |
| Detent slip (>= 45 deg or wrong detent) | 7 | 14.9% | 1, 20, 24, 32, 33, 41, 49 |
| Roll timeout / off-seat landing (x < 82 mm) | 7 | 14.9% | 22, 28, 30, 35, 40, 43, 45 |
| Off-seat / TurnU handoff rejection | 1 | 2.1% | 7 |
| Roll execution timeout | 1 | 2.1% | 23 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 5/21 | Move 6 R2 | `yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 48.6 deg | last_rel_mm=[-6.7, 3.1, -14.7] — [Move 6 R2] Layer left its detent during yaw: 48.6 deg |
| 2 | 8/21 | Move 9 U' | `roll` | TurnU execution timeout | 33.2 deg | cube=[0.0797, -0.0158, 0.0286] — [Move 9 U'] TURN U TIMEOUT at turn 1/1 (ang=0.0 deg; cube=[0.0797; -0.0158; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 3 | 17/21 | Move 18 R2 | `yaw yaw roll` | Yaw execution timeout | 33.4 deg | cube=[0.0601, 0.0154, 0.0286] — [Move 18 R2] YAW TIMEOUT (closest error=93.8 deg; peak layer twist=4.9 deg; cube=[0.0601; 0.0154; 0.0286] m; hinge=+0.0 deg) |
| 4 | 11/21 | Move 12 F2 | `yaw yaw yaw roll` | Yaw execution timeout | 32.7 deg | cube=[0.0596, 0.0148, 0.0286] — [Move 12 F2] YAW TIMEOUT (closest error=107.7 deg; peak layer twist=1.6 deg; cube=[0.0596; 0.0148; 0.0286] m; hinge=+0.0 deg) |
| 5 | 5/21 | Move 6 B | `yaw roll` | TurnU execution timeout | 37.8 deg | cube=[0.0797, -0.0141, 0.0286] — [Move 6 B] TURN U TIMEOUT at turn 1/3 (ang=0.0 deg; cube=[0.0797; -0.0141; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 6 | 5/22 | Move 6 F' | `yaw yaw yaw roll` | Yaw execution timeout | 26.0 deg | cube=[0.0593, 0.0158, 0.0286] — [Move 6 F'] YAW TIMEOUT (closest error=95.4 deg; peak layer twist=3.5 deg; cube=[0.0593; 0.0158; 0.0286] m; hinge=+0.0 deg) |
| 7 | 17/21 | Move 18 U2 | `yaw yaw roll` | Off-seat / TurnU handoff rejection | 33.7 deg | last_rel_mm=[12.1, -6.4, -11.8] — [Move 18 U2] Cube tilted during TurnU preparation |
| 8 | 6/19 | Move 7 R' | `roll` | TurnU execution timeout | 32.4 deg | cube=[0.0789, -0.0133, 0.0286] — [Move 7 R'] TURN U TIMEOUT at turn 1/1 (ang=0.0 deg; cube=[0.0789; -0.0133; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 10 | 3/20 | Move 4 U2 | `yaw yaw yaw roll` | TurnU execution timeout | 27.9 deg | cube=[0.0626, 0.0009, 0.0286] — [Move 4 U2] TURN U TIMEOUT at turn 1/2 (ang=-3.4 deg; cube=[0.0626; 0.0009; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 11 | 15/21 | Move 16 F2 | `yaw yaw roll` | Yaw execution timeout | 32.0 deg | cube=[0.0581, 0.016, 0.0286] — [Move 16 F2] YAW TIMEOUT (closest error=97.3 deg; peak layer twist=5.1 deg; cube=[0.0581; 0.016; 0.0286] m; hinge=+0.0 deg) |
| 12 | 7/21 | Move 8 L | `yaw yaw yaw roll` | Yaw execution timeout | 32.7 deg | cube=[0.0604, 0.0147, 0.0286] — [Move 8 L] YAW TIMEOUT (closest error=107.5 deg; peak layer twist=3.4 deg; cube=[0.0604; 0.0147; 0.0286] m; hinge=+0.0 deg) |
| 13 | 19/20 | Move 20 R2 | `yaw yaw yaw roll` | Yaw execution timeout | 33.6 deg | cube=[0.0596, 0.0164, 0.0286] — [Move 20 R2] YAW TIMEOUT (closest error=101.3 deg; peak layer twist=3.5 deg; cube=[0.0596; 0.0164; 0.0286] m; hinge=+0.0 deg) |
| 16 | 14/21 | Move 15 F2 | `yaw yaw yaw roll` | TurnU execution timeout | 34.1 deg | cube=[0.0781, -0.014, 0.0286] — [Move 15 F2] TURN U TIMEOUT at turn 1/2 (ang=0.0 deg; cube=[0.0781; -0.014; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 17 | 2/20 | Move 3 D | `roll` | TurnU execution timeout | 32.1 deg | cube=[0.0778, -0.0139, 0.0286] — [Move 3 D] TURN U TIMEOUT at turn 1/3 (ang=0.0 deg; cube=[0.0778; -0.0139; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 18 | 14/21 | Move 15 B2 | `roll roll` | TurnU execution timeout | 33.1 deg | cube=[0.0631, 0.0195, 0.0284] — [Move 15 B2] TURN U TIMEOUT at turn 1/2 (ang=40.9 deg; cube=[0.0631; 0.0195; 0.0284]; palm=[0.095; 0.0; 0.045]) |
| 19 | 5/22 | Move 6 L2 | `yaw yaw yaw roll` | Yaw execution timeout | 32.6 deg | cube=[0.0594, 0.0156, 0.0286] — [Move 6 L2] YAW TIMEOUT (closest error=99.6 deg; peak layer twist=4.7 deg; cube=[0.0594; 0.0156; 0.0286] m; hinge=+0.0 deg) |
| 20 | 12/21 | Move 13 L2 | `yaw roll` | Detent slip (>= 45 deg or wrong detent) | 32.4 deg | last_rel_mm=[-10.0, 4.1, -10.2] — [Move 13 L2] Layer passed the intended detent: 135.1 deg for target 90 deg |
| 21 | 18/21 | Move 19 U | `yaw roll` | TurnU execution timeout | 32.5 deg | cube=[0.0634, 0.0007, 0.0286] — [Move 19 U] TURN U TIMEOUT at turn 1/3 (ang=-3.8 deg; cube=[0.0634; 0.0007; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 22 | 4/21 | Move 5 D | `yaw yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 32.1 deg | cube=[0.0757, 0.0085, 0.0292] — [Move 5 D] ROLL TIMEOUT (closest error=70.6 deg; peak layer twist=30.8 deg; cube=[0.0757; 0.0085; 0.0292] m; hinge=-6.3 deg) |
| 23 | 1/21 | Move 2 B' | `yaw yaw yaw roll` | Roll execution timeout | 25.7 deg | cube=[0.1142, -0.0057, 0.0287] — [Move 2 B'] ROLL TIMEOUT (closest error=4.2 deg; peak layer twist=25.7 deg; cube=[0.1142; -0.0057; 0.0287] m; hinge=+1.6 deg) |
| 24 | 15/22 | Move 16 B2 | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 45.3 deg | last_rel_mm=[-9.3, 0.1, -16.4] — [Move 16 B2] Layer left its detent during yaw: 45.3 deg |
| 25 | 7/22 | Move 8 R2 | `yaw yaw roll` | Yaw execution timeout | 34.3 deg | cube=[0.0572, 0.0167, 0.0286] — [Move 8 R2] YAW TIMEOUT (closest error=95.9 deg; peak layer twist=7.0 deg; cube=[0.0572; 0.0167; 0.0286] m; hinge=+0.0 deg) |
| 26 | 5/20 | Move 6 R' | `yaw roll` | Yaw execution timeout | 27.0 deg | cube=[0.0546, 0.0063, 0.0286] — [Move 6 R'] YAW TIMEOUT (closest error=23.8 deg; peak layer twist=14.1 deg; cube=[0.0546; 0.0063; 0.0286] m; hinge=+0.6 deg) |
| 27 | 9/21 | Move 10 F | `yaw yaw yaw roll` | Yaw execution timeout | 32.7 deg | cube=[0.0598, 0.0153, 0.0286] — [Move 10 F] YAW TIMEOUT (closest error=103.6 deg; peak layer twist=4.5 deg; cube=[0.0598; 0.0153; 0.0286] m; hinge=+0.0 deg) |
| 28 | 6/21 | Move 7 U | `yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 31.6 deg | cube=[0.0675, 0.0084, 0.03] — [Move 7 U] ROLL TIMEOUT (closest error=59.9 deg; peak layer twist=29.4 deg; cube=[0.0675; 0.0084; 0.03] m; hinge=-4.7 deg) |
| 29 | 4/20 | Move 5 B' | `yaw yaw yaw roll` | Yaw execution timeout | 32.1 deg | cube=[0.0597, 0.015, 0.0286] — [Move 5 B'] YAW TIMEOUT (closest error=98.2 deg; peak layer twist=4.7 deg; cube=[0.0597; 0.015; 0.0286] m; hinge=+0.0 deg) |
| 30 | 19/21 | Move 20 F2 | `yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 32.7 deg | cube=[0.0779, 0.0075, 0.0326] — [Move 20 F2] ROLL TIMEOUT (closest error=59.6 deg; peak layer twist=29.0 deg; cube=[0.0779; 0.0075; 0.0326] m; hinge=-12.0 deg) |
| 31 | 6/20 | Move 7 L | `yaw roll` | TurnU execution timeout | 32.9 deg | cube=[0.0812, -0.0119, 0.0286] — [Move 7 L] TURN U TIMEOUT at turn 1/3 (ang=-0.0 deg; cube=[0.0812; -0.0119; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 32 | 8/20 | Move 9 B2 | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 48.3 deg | last_rel_mm=[-27.1, 4.9, -16.4] — [Move 9 B2] Layer left its detent during roll: 48.3 deg |
| 33 | 12/20 | Move 13 D | `roll roll` | Detent slip (>= 45 deg or wrong detent) | 45.8 deg | last_rel_mm=[-6.2, -1.6, -16.1] — [Move 13 D] Layer left its detent during roll: 45.8 deg |
| 34 | 3/22 | Move 4 U' | `yaw yaw yaw roll` | Yaw execution timeout | 31.3 deg | cube=[0.0599, 0.0143, 0.0286] — [Move 4 U'] YAW TIMEOUT (closest error=107.7 deg; peak layer twist=2.3 deg; cube=[0.0599; 0.0143; 0.0286] m; hinge=+0.0 deg) |
| 35 | 16/22 | Move 17 R2 | `yaw yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 33.4 deg | cube=[0.0705, 0.0093, 0.0298] — [Move 17 R2] ROLL TIMEOUT (closest error=61.1 deg; peak layer twist=28.0 deg; cube=[0.0705; 0.0093; 0.0298] m; hinge=-7.2 deg) |
| 36 | 6/21 | Move 7 D | `yaw yaw yaw roll` | TurnU execution timeout | 33.8 deg | cube=[0.0827, -0.0115, 0.0286] — [Move 7 D] TURN U TIMEOUT at turn 1/3 (ang=0.0 deg; cube=[0.0827; -0.0115; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 37 | 1/20 | Move 2 R' | `yaw yaw roll` | Yaw execution timeout | 27.0 deg | cube=[0.0546, 0.0166, 0.0286] — [Move 2 R'] YAW TIMEOUT (closest error=97.7 deg; peak layer twist=5.8 deg; cube=[0.0546; 0.0166; 0.0286] m; hinge=+1.3 deg) |
| 38 | 15/21 | Move 16 D | `roll` | TurnU execution timeout | 34.3 deg | cube=[0.082, -0.0148, 0.0286] — [Move 16 D] TURN U TIMEOUT at turn 1/3 (ang=-0.0 deg; cube=[0.082; -0.0148; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 39 | 8/21 | Move 9 B' | `yaw yaw yaw roll` | TurnU execution timeout | 31.8 deg | cube=[0.0803, -0.0127, 0.0286] — [Move 9 B'] TURN U TIMEOUT at turn 1/1 (ang=-0.0 deg; cube=[0.0803; -0.0127; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 40 | 6/16 | Move 7 F | `yaw yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 32.6 deg | cube=[0.0686, 0.0052, 0.0285] — [Move 7 F] ROLL TIMEOUT (closest error=79.9 deg; peak layer twist=28.3 deg; cube=[0.0686; 0.0052; 0.0285] m; hinge=+4.7 deg) |
| 41 | 13/21 | Move 14 L2 | `roll roll` | Detent slip (>= 45 deg or wrong detent) | 58.1 deg | last_rel_mm=[-5.6, -4.9, -12.7] — [Move 14 L2] Layer left its detent during roll: 58.1 deg |
| 42 | 4/19 | Move 5 R' | `yaw yaw roll` | Yaw execution timeout | 31.6 deg | cube=[0.0541, 0.0065, 0.0286] — [Move 5 R'] YAW TIMEOUT (closest error=20.4 deg; peak layer twist=10.5 deg; cube=[0.0541; 0.0065; 0.0286] m; hinge=+0.5 deg) |
| 43 | 3/21 | Move 4 R | `yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 33.1 deg | cube=[0.076, 0.008, 0.0287] — [Move 4 R] ROLL TIMEOUT (closest error=65.1 deg; peak layer twist=26.8 deg; cube=[0.076; 0.008; 0.0287] m; hinge=-12.9 deg) |
| 44 | 3/22 | Move 4 R2 | `yaw yaw yaw roll` | TurnU execution timeout | 24.7 deg | cube=[0.0794, -0.0149, 0.0286] — [Move 4 R2] TURN U TIMEOUT at turn 1/2 (ang=0.0 deg; cube=[0.0794; -0.0149; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 45 | 13/21 | Move 14 D' | `yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 34.7 deg | cube=[0.0698, 0.0127, 0.0293] — [Move 14 D'] ROLL TIMEOUT (closest error=81.0 deg; peak layer twist=28.7 deg; cube=[0.0698; 0.0127; 0.0293] m; hinge=-8.4 deg) |
| 46 | 5/21 | Move 6 B2 | `yaw yaw yaw roll` | Yaw execution timeout | 30.9 deg | cube=[0.06, 0.0145, 0.0286] — [Move 6 B2] YAW TIMEOUT (closest error=100.3 deg; peak layer twist=3.9 deg; cube=[0.06; 0.0145; 0.0286] m; hinge=+0.0 deg) |
| 47 | 8/20 | Move 9 U | `yaw roll` | TurnU execution timeout | 30.8 deg | cube=[0.0663, 0.0003, 0.0286] — [Move 9 U] TURN U TIMEOUT at turn 1/3 (ang=-7.1 deg; cube=[0.0663; 0.0003; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 48 | 2/21 | Move 3 R | `yaw yaw yaw roll` | Yaw execution timeout | 37.6 deg | cube=[0.0602, 0.0157, 0.0286] — [Move 3 R] YAW TIMEOUT (closest error=99.1 deg; peak layer twist=5.1 deg; cube=[0.0602; 0.0157; 0.0286] m; hinge=+0.0 deg) |
| 49 | 4/21 | Move 5 R | `yaw roll` | Detent slip (>= 45 deg or wrong detent) | 45.3 deg | last_rel_mm=[-26.7, 12.7, -15.9] — [Move 5 R] Layer left its detent during roll: 45.3 deg |
| 50 | 13/21 | Move 14 F2 | `yaw yaw yaw roll` | TurnU execution timeout | 32.7 deg | cube=[0.0811, -0.0159, 0.0286] — [Move 14 F2] TURN U TIMEOUT at turn 1/2 (ang=-0.0 deg; cube=[0.0811; -0.0159; 0.0286]; palm=[0.095; 0.0; 0.045]) |
