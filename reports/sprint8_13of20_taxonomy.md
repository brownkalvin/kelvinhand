# Phase 4 hardware fidelity

## Summary Metrics
- **Total Seeds**: 20
- **PASS / FAIL**: 13 PASS / 7 FAIL (65.0%)
- **Exit Gate (>= 17/20)**: FAIL
- **Cube Drop Events**: 0 (seeds: None)
- **Route Retries**: 0
- **Sim Time (PASS)**: mean=285.43s | median=277.70s | min=240.80s | max=354.75s
- **Kociemba Moves (PASS)**: mean=20.6 | min=19 | max=21
- **Peak Layer Twist (PASS)**: mean=29.1 deg | max=36.8 deg
- **Peak Layer Twist (ALL)**: mean=31.1 deg | max=45.9 deg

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
