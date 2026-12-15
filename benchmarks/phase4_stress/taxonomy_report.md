# Phase 4 hardware fidelity

## Summary Metrics
- **Total Seeds**: 100
- **PASS / FAIL**: 25 PASS / 75 FAIL (25.0%)
- **Exit Gate (>= 85/100)**: FAIL
- **Cube Drop Events**: 0 (seeds: None)
- **Route Retries**: 0
- **Sim Time (PASS)**: mean=277.13s | median=277.30s | min=218.15s | max=335.00s
- **Kociemba Moves (PASS)**: mean=20.5 | min=18 | max=22
- **Peak Layer Twist (PASS)**: mean=30.1 deg | max=42.5 deg
- **Peak Layer Twist (ALL)**: mean=31.5 deg | max=56.2 deg

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| TurnU execution timeout | 30 | 40.0% | 1, 6, 7, 12, 16, 18, 19, 26, 32, 38, 45, 49, 50, 52, 54, 55, 60, 61, 62, 68, 70, 76, 81, 83, 85, 87, 91, 93, 95, 100 |
| Off-seat / TurnU handoff rejection | 17 | 22.7% | 2, 8, 14, 21, 23, 31, 37, 40, 41, 46, 56, 59, 64, 65, 66, 84, 94 |
| Detent slip (>= 45 deg or wrong detent) | 14 | 18.7% | 5, 9, 25, 36, 44, 48, 63, 88, 90, 92, 96, 97, 98, 99 |
| Yaw timeout in rear palm (x < 64 mm) | 11 | 14.7% | 3, 13, 15, 20, 22, 27, 28, 34, 43, 75, 89 |
| Roll execution timeout | 2 | 2.7% | 67, 74 |
| Roll timeout / off-seat landing (x < 82 mm) | 1 | 1.3% | 82 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 1/21 | Move 2 D2 | `roll roll` | TurnU execution timeout | 17.7 deg | cube=[0.0965, 0.0017, 0.0286] — [Move 2 D2] TURN U TIMEOUT at turn 1/2 (ang=-0.8 deg, cube=[0.0965, 0.0017, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 2 | 19/21 | Move 20 U' | `yaw yaw yaw roll` | Off-seat / TurnU handoff rejection | 29.8 deg | last_rel_mm=[0.9, 3.3, -16.3] — [Move 20 U'] Cube lost its settled top-face pose during TurnU |
| 3 | 4/21 | Move 5 L | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 19.7 deg | cube=[0.0337, 0.0142, 0.0285] — [Move 5 L] YAW TIMEOUT (closest error=3.7 deg, peak layer twist=17.5 deg, cube=[0.0337, 0.0142, 0.0285] m, hinge=+0.9 deg) |
| 5 | 8/21 | Move 9 D' | `yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 45.6 deg | last_rel_mm=[-17.8, 3.2, -16.4] — [Move 9 D'] Layer left its detent during roll: 45.6 deg |
| 6 | 1/22 | Move 2 B | `yaw yaw yaw roll` | TurnU execution timeout | 36.7 deg | cube=[0.0645, 0.0219, 0.0286] — [Move 2 B] TURN U TIMEOUT at turn 3/3 (ang=180.3 deg, cube=[0.0645, 0.0219, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 7 | 11/21 | Move 12 L2 | `roll roll` | TurnU execution timeout | 37.9 deg | cube=[0.1429, -0.0053, 0.0166] — [Move 12 L2] TURN U TIMEOUT at turn 1/2 (ang=-3.3 deg, cube=[0.1429, -0.0053, 0.0166], palm=[0.095, 0.0, 0.045]) |
| 8 | 17/19 | Move 18 D | `roll` | Off-seat / TurnU handoff rejection | 40.5 deg | last_rel_mm=[0.1, 2.6, -16.0] — [Move 18 D] Cube lost its settled top-face pose during TurnU |
| 9 | 2/20 | Move 3 U2 | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 45.4 deg | last_rel_mm=[-2.8, 3.5, -16.1] — [Move 3 U2] Layer left its detent during yaw: 45.4 deg |
| 12 | 1/21 | Move 2 R | `roll` | TurnU execution timeout | 20.4 deg | cube=[0.075, 0.018, 0.0286] — [Move 2 R] TURN U TIMEOUT at turn 3/3 (ang=179.4 deg, cube=[0.075, 0.018, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 13 | 6/20 | Move 7 F | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 31.4 deg | cube=[0.0331, 0.0146, 0.0286] — [Move 7 F] YAW TIMEOUT (closest error=6.8 deg, peak layer twist=29.5 deg, cube=[0.0331, 0.0146, 0.0286] m, hinge=+1.9 deg) |
| 14 | 0/17 | Move 1 F' | `yaw roll` | Off-seat / TurnU handoff rejection | 26.3 deg | last_rel_mm=[0.5, 3.5, -16.3] — [Move 1 F'] Cube lost its settled top-face pose during TurnU |
| 15 | 1/20 | Move 2 B' | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 38.3 deg | cube=[0.0351, 0.0225, 0.0286] — [Move 2 B'] YAW TIMEOUT (closest error=34.2 deg, peak layer twist=38.3 deg, cube=[0.0351, 0.0225, 0.0286] m, hinge=-2.5 deg) |
| 16 | 10/21 | Move 11 B | `yaw yaw yaw roll` | TurnU execution timeout | 29.5 deg | cube=[0.0905, 0.0061, 0.0286] — [Move 11 B] TURN U TIMEOUT at turn 3/3 (ang=179.9 deg, cube=[0.0905, 0.0061, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 18 | 15/21 | Move 16 U | `yaw yaw roll` | TurnU execution timeout | 37.3 deg | cube=[0.075, 0.0177, 0.0286] — [Move 16 U] TURN U TIMEOUT at turn 2/3 (ang=88.7 deg, cube=[0.075, 0.0177, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 19 | 3/22 | Move 4 D | `yaw yaw roll` | TurnU execution timeout | 24.7 deg | cube=[0.0741, 0.0175, 0.0286] — [Move 4 D] TURN U TIMEOUT at turn 3/3 (ang=178.2 deg, cube=[0.0741, 0.0175, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 20 | 3/21 | Move 4 L' | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 28.7 deg | cube=[0.0342, 0.0138, 0.0286] — [Move 4 L'] YAW TIMEOUT (closest error=3.7 deg, peak layer twist=16.7 deg, cube=[0.0342, 0.0138, 0.0286] m, hinge=+0.9 deg) |
| 21 | 6/21 | Move 7 B' | `roll` | Off-seat / TurnU handoff rejection | 29.6 deg | last_rel_mm=[3.7, 3.1, -16.4] — [Move 7 B'] Cube lost its settled top-face pose during TurnU |
| 22 | 4/21 | Move 5 D | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 32.4 deg | cube=[0.0378, 0.0131, 0.0286] — [Move 5 D] YAW TIMEOUT (closest error=0.6 deg, peak layer twist=32.4 deg, cube=[0.0378, 0.0131, 0.0286] m, hinge=+1.0 deg) |
| 23 | 6/21 | Move 7 L | `roll roll` | Off-seat / TurnU handoff rejection | 30.1 deg | last_rel_mm=[-3.7, 3.5, -15.8] — [Move 7 L] Cube lost its settled top-face pose during TurnU |
| 25 | 6/22 | Move 7 B | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.2 deg | last_rel_mm=[-12.3, 3.2, -16.4] — [Move 7 B] Layer left its detent during roll: 45.2 deg |
| 26 | 11/20 | Move 12 D | `yaw roll` | TurnU execution timeout | 27.2 deg | cube=[0.0885, -0.0037, 0.0286] — [Move 12 D] TURN U TIMEOUT at turn 1/3 (ang=51.1 deg, cube=[0.0885, -0.0037, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 27 | 7/21 | Move 8 R2 | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 31.9 deg | cube=[0.0487, 0.0099, 0.0286] — [Move 8 R2] YAW TIMEOUT (closest error=99.4 deg, peak layer twist=24.1 deg, cube=[0.0487, 0.0099, 0.0286] m, hinge=-0.1 deg) |
| 28 | 3/21 | Move 4 L2 | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 37.4 deg | cube=[0.0335, 0.0201, 0.0286] — [Move 4 L2] YAW TIMEOUT (closest error=28.9 deg, peak layer twist=37.4 deg, cube=[0.0335, 0.0201, 0.0286] m, hinge=-3.5 deg) |
| 31 | 10/20 | Move 11 L' | `yaw roll` | Off-seat / TurnU handoff rejection | 36.5 deg | last_rel_mm=[-0.2, 2.9, -15.8] — [Move 11 L'] Cube lost its settled top-face pose during TurnU |
| 32 | 0/20 | Move 1 R | `roll` | TurnU execution timeout | 14.4 deg | cube=[0.09, 0.0058, 0.0286] — [Move 1 R] TURN U TIMEOUT at turn 3/3 (ang=175.2 deg, cube=[0.09, 0.0058, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 34 | 1/22 | Move 2 R2 | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 24.8 deg | cube=[0.0502, 0.0099, 0.0286] — [Move 2 R2] YAW TIMEOUT (closest error=100.7 deg, peak layer twist=15.3 deg, cube=[0.0502, 0.0099, 0.0286] m, hinge=-0.1 deg) |
| 36 | 1/21 | Move 2 D | `roll roll` | Detent slip (>= 45 deg or wrong detent) | 45.0 deg | last_rel_mm=[-14.0, -0.3, -16.4] — [Move 2 D] Layer left its detent during roll: 45.0 deg |
| 37 | 0/20 | Move 1 D' | `roll roll` | Off-seat / TurnU handoff rejection | 18.3 deg | last_rel_mm=[-1.9, 3.3, -16.1] — [Move 1 D'] Cube lost its settled top-face pose during TurnU |
| 38 | 3/21 | Move 4 B | `roll` | TurnU execution timeout | 25.8 deg | cube=[0.0869, -0.0095, 0.0286] — [Move 4 B] TURN U TIMEOUT at turn 3/3 (ang=181.9 deg, cube=[0.0869, -0.0095, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 40 | 9/16 | Move 10 L | `yaw yaw yaw roll` | Off-seat / TurnU handoff rejection | 30.0 deg | last_rel_mm=[0.3, 3.1, -16.2] — [Move 10 L] Cube lost its settled top-face pose during TurnU |
| 41 | 0/21 | Move 1 F2 | `yaw roll` | Off-seat / TurnU handoff rejection | 26.0 deg | last_rel_mm=[1.4, 3.1, -16.3] — [Move 1 F2] Cube lost its settled top-face pose during TurnU |
| 43 | 2/21 | Move 3 U | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 21.0 deg | cube=[0.0313, 0.0167, 0.0286] — [Move 3 U] YAW TIMEOUT (closest error=11.2 deg, peak layer twist=15.9 deg, cube=[0.0313, 0.0167, 0.0286] m, hinge=+1.9 deg) |
| 44 | 4/22 | Move 5 L' | `roll roll` | Detent slip (>= 45 deg or wrong detent) | 46.1 deg | last_rel_mm=[-15.2, -0.0, -16.4] — [Move 5 L'] Layer left its detent during roll: 46.1 deg |
| 45 | 18/21 | Move 19 D | `roll` | TurnU execution timeout | 25.7 deg | cube=[0.0876, -0.0097, 0.0286] — [Move 19 D] TURN U TIMEOUT at turn 3/3 (ang=181.0 deg, cube=[0.0876, -0.0097, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 46 | 2/21 | Move 3 L' | `yaw yaw roll` | Off-seat / TurnU handoff rejection | 28.9 deg | last_rel_mm=[-0.7, 3.2, -16.0] — [Move 3 L'] Cube lost its settled top-face pose during TurnU |
| 48 | 2/21 | Move 3 R | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 47.2 deg | last_rel_mm=[3.0, 3.6, -15.8] — [Move 3 R] Layer left its detent during yaw: 47.2 deg |
| 49 | 4/21 | Move 5 R | `yaw roll` | TurnU execution timeout | 35.4 deg | cube=[0.0841, 0.0023, 0.0286] — [Move 5 R] TURN U TIMEOUT at turn 2/3 (ang=133.2 deg, cube=[0.0841, 0.0023, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 50 | 6/21 | Move 7 L2 | `yaw yaw yaw roll` | TurnU execution timeout | 29.5 deg | cube=[0.0897, 0.0132, 0.0286] — [Move 7 L2] TURN U TIMEOUT at turn 2/2 (ang=89.0 deg, cube=[0.0897, 0.0132, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 52 | 12/21 | Move 13 R2 | `yaw roll` | TurnU execution timeout | 40.2 deg | cube=[0.088, -0.0066, 0.0286] — [Move 13 R2] TURN U TIMEOUT at turn 2/2 (ang=92.2 deg, cube=[0.088, -0.0066, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 54 | 9/20 | Move 10 L | `roll` | TurnU execution timeout | 32.4 deg | cube=[0.0729, 0.0186, 0.0286] — [Move 10 L] TURN U TIMEOUT at turn 3/3 (ang=179.4 deg, cube=[0.0729, 0.0186, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 55 | 1/22 | Move 2 R | `roll` | TurnU execution timeout | 34.8 deg | cube=[0.0873, -0.0037, 0.0286] — [Move 2 R] TURN U TIMEOUT at turn 3/3 (ang=230.3 deg, cube=[0.0873, -0.0037, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 56 | 20/21 | Move 21 L2 | `roll` | Off-seat / TurnU handoff rejection | 31.2 deg | last_rel_mm=[3.1, 3.7, -16.4] — [Move 21 L2] Cube lost its settled top-face pose during TurnU |
| 59 | 17/22 | Move 18 B2 | `yaw yaw roll` | Off-seat / TurnU handoff rejection | 32.9 deg | xy=17.7 mm, dz=-12.8 mm — [Move 18 B2] Cube off-seat before TurnU (xy=17.7 mm, dz=-12.8 mm) |
| 60 | 1/20 | Move 2 B2 | `yaw yaw yaw roll` | TurnU execution timeout | 17.8 deg | cube=[0.0854, 0.0042, 0.0286] — [Move 2 B2] TURN U TIMEOUT at turn 2/2 (ang=182.9 deg, cube=[0.0854, 0.0042, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 61 | 2/21 | Move 3 L' | `roll` | TurnU execution timeout | 26.2 deg | cube=[0.087, 0.0092, 0.0286] — [Move 3 L'] TURN U TIMEOUT at turn 1/1 (ang=81.9 deg, cube=[0.087, 0.0092, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 62 | 1/20 | Move 2 U | `yaw yaw roll` | TurnU execution timeout | 29.8 deg | cube=[0.0937, 0.0093, 0.0286] — [Move 2 U] TURN U TIMEOUT at turn 2/3 (ang=90.0 deg, cube=[0.0937, 0.0093, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 63 | 2/20 | Move 3 B2 | `roll roll` | Detent slip (>= 45 deg or wrong detent) | 48.4 deg | last_rel_mm=[-14.4, 0.5, -16.4] — [Move 3 B2] Layer left its detent during roll: 48.4 deg |
| 64 | 15/22 | Move 16 B2 | `yaw yaw roll` | Off-seat / TurnU handoff rejection | 32.3 deg | last_rel_mm=[-3.0, 3.2, -16.1] — [Move 16 B2] Cube lost its settled top-face pose during TurnU |
| 65 | 11/21 | Move 12 B2 | `roll` | Off-seat / TurnU handoff rejection | 36.8 deg | last_rel_mm=[-2.5, 3.3, -16.3] — [Move 12 B2] Cube lost its settled top-face pose during TurnU |
| 66 | 16/19 | Move 17 F2 | `yaw yaw roll` | Off-seat / TurnU handoff rejection | 42.4 deg | last_rel_mm=[3.4, 3.0, -16.0] — [Move 17 F2] Cube lost its settled top-face pose during TurnU |
| 67 | 7/21 | Move 8 F | `yaw roll` | Roll execution timeout | 34.5 deg | cube=[0.1039, -0.0261, 0.0285] — [Move 8 F] ROLL TIMEOUT (closest error=90.5 deg, peak layer twist=31.6 deg, cube=[0.1039, -0.0261, 0.0285] m, hinge=-1.3 deg) |
| 68 | 0/21 | Move 1 U | `already up / N/A` | TurnU execution timeout | 0.0 deg | cube=[0.1063, 0.0097, 0.0281] — [Move 1 U] TURN U TIMEOUT at turn 2/3 (ang=90.0 deg, cube=[0.1063, 0.0097, 0.0281], palm=[0.095, 0.0, 0.045]) |
| 70 | 1/21 | Move 2 R | `roll` | TurnU execution timeout | 20.9 deg | cube=[0.087, -0.0112, 0.0286] — [Move 2 R] TURN U TIMEOUT at turn 2/3 (ang=91.2 deg, cube=[0.087, -0.0112, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 74 | 0/18 | Move 1 B' | `yaw yaw yaw roll` | Roll execution timeout | 27.5 deg | cube=[0.096, -0.0137, 0.0286] — [Move 1 B'] ROLL TIMEOUT (closest error=89.2 deg, peak layer twist=25.5 deg, cube=[0.096, -0.0137, 0.0286] m, hinge=+0.1 deg) |
| 75 | 1/20 | Move 2 B | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 20.4 deg | cube=[0.0475, 0.0109, 0.0286] — [Move 2 B] YAW TIMEOUT (closest error=95.5 deg, peak layer twist=20.4 deg, cube=[0.0475, 0.0109, 0.0286] m, hinge=+0.2 deg) |
| 76 | 1/22 | Move 2 F | `yaw roll` | TurnU execution timeout | 36.8 deg | cube=[0.0937, 0.0047, 0.0286] — [Move 2 F] TURN U TIMEOUT at turn 2/3 (ang=87.3 deg, cube=[0.0937, 0.0047, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 81 | 0/18 | Move 1 D | `roll roll` | TurnU execution timeout | 15.5 deg | cube=[0.0661, 0.0213, 0.0286] — [Move 1 D] TURN U TIMEOUT at turn 2/3 (ang=90.0 deg, cube=[0.0661, 0.0213, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 82 | 14/20 | Move 15 D2 | `roll` | Roll timeout / off-seat landing (x < 82 mm) | 36.3 deg | cube=[0.0717, 0.0099, 0.0286] — [Move 15 D2] ROLL TIMEOUT (closest error=46.5 deg, peak layer twist=31.2 deg, cube=[0.0717, 0.0099, 0.0286] m, hinge=-5.3 deg) |
| 83 | 11/21 | Move 12 U2 | `yaw yaw roll` | TurnU execution timeout | 24.1 deg | cube=[0.0904, 0.0054, 0.0286] — [Move 12 U2] TURN U TIMEOUT at turn 2/2 (ang=89.2 deg, cube=[0.0904, 0.0054, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 84 | 0/21 | Move 1 L' | `yaw yaw roll` | Off-seat / TurnU handoff rejection | 38.3 deg | last_rel_mm=[1.3, 3.1, -16.3] — [Move 1 L'] Cube lost its settled top-face pose during TurnU |
| 85 | 19/22 | Move 20 L2 | `yaw roll` | TurnU execution timeout | 23.3 deg | cube=[0.0876, -0.0112, 0.0286] — [Move 20 L2] TURN U TIMEOUT at turn 2/2 (ang=91.1 deg, cube=[0.0876, -0.0112, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 87 | 0/21 | Move 1 U | `already up / N/A` | TurnU execution timeout | 0.0 deg | cube=[0.0857, -0.0003, 0.0286] — [Move 1 U] TURN U TIMEOUT at turn 3/3 (ang=228.7 deg, cube=[0.0857, -0.0003, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 88 | 2/21 | Move 3 B | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 51.9 deg | last_rel_mm=[-1.3, 2.6, -16.3] — [Move 3 B] Layer left its detent during yaw: 51.9 deg |
| 89 | 7/21 | Move 8 F' | `yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 27.6 deg | cube=[0.0408, 0.0168, 0.0286] — [Move 8 F'] YAW TIMEOUT (closest error=0.2 deg, peak layer twist=27.0 deg, cube=[0.0408, 0.0168, 0.0286] m, hinge=-1.0 deg) |
| 90 | 3/20 | Move 4 F' | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 55.7 deg | last_rel_mm=[-1.6, 2.8, -16.3] — [Move 4 F'] Layer left its detent during yaw: 55.7 deg |
| 91 | 2/22 | Move 3 L | `roll roll` | TurnU execution timeout | 24.1 deg | cube=[0.0903, -0.0026, 0.0286] — [Move 3 L] TURN U TIMEOUT at turn 3/3 (ang=181.6 deg, cube=[0.0903, -0.0026, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 92 | 0/21 | Move 1 R | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.3 deg | last_rel_mm=[-3.0, 2.0, 5.0] — [Move 1 R] Layer left its detent during roll: 45.3 deg |
| 93 | 5/20 | Move 6 F | `roll` | TurnU execution timeout | 39.3 deg | cube=[0.0888, -0.0097, 0.0286] — [Move 6 F] TURN U TIMEOUT at turn 2/3 (ang=92.3 deg, cube=[0.0888, -0.0097, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 94 | 8/19 | Move 9 B | `yaw roll` | Off-seat / TurnU handoff rejection | 26.4 deg | last_rel_mm=[1.1, 3.0, -16.2] — [Move 9 B] Cube lost its settled top-face pose during TurnU |
| 95 | 1/21 | Move 2 L | `yaw yaw roll` | TurnU execution timeout | 25.3 deg | cube=[0.0917, 0.0062, 0.0286] — [Move 2 L] TURN U TIMEOUT at turn 1/3 (ang=-2.2 deg, cube=[0.0917, 0.0062, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 96 | 2/20 | Move 3 B' | `roll roll` | Detent slip (>= 45 deg or wrong detent) | 45.1 deg | last_rel_mm=[-12.8, 5.6, -16.4] — [Move 3 B'] Layer left its detent during roll: 45.1 deg |
| 97 | 4/21 | Move 5 B' | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.2 deg | last_rel_mm=[-14.3, 1.9, -16.4] — [Move 5 B'] Layer left its detent during roll: 45.2 deg |
| 98 | 2/20 | Move 3 L' | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 45.9 deg | last_rel_mm=[-0.2, 3.2, -16.2] — [Move 3 L'] Layer left its detent during yaw: 45.9 deg |
| 99 | 4/21 | Move 5 L | `roll` | Detent slip (>= 45 deg or wrong detent) | 56.2 deg | last_rel_mm=[-15.7, -0.7, -16.4] — [Move 5 L] Layer left its detent during roll: 56.2 deg |
| 100 | 2/20 | Move 3 F2 | `yaw roll` | TurnU execution timeout | 29.2 deg | cube=[0.0857, 0.0109, 0.0286] — [Move 3 F2] TURN U TIMEOUT at turn 2/2 (ang=85.2 deg, cube=[0.0857, 0.0109, 0.0286], palm=[0.095, 0.0, 0.045]) |
