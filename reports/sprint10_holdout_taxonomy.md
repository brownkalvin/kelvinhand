# Gate 2 Sprint 10 Unseen Holdout (Seeds 21-30)

## Summary Metrics
- **Total Seeds**: 10
- **PASS / FAIL**: 6 PASS / 4 FAIL (60.0%)
- **Exit Gate (>= 8/10)**: FAIL
- **Cube Drop Events**: 0 (seeds: None)
- **Route Retries**: 0
- **Sim Time (PASS)**: mean=289.47s | median=300.80s | min=245.00s | max=325.30s
- **Kociemba Moves (PASS)**: mean=20.8 | min=20 | max=21
- **Peak Layer Twist (PASS)**: mean=29.9 deg | max=34.6 deg
- **Peak Layer Twist (ALL)**: mean=32.1 deg | max=47.1 deg

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Detent slip (>= 45 deg or wrong detent) | 2 | 50.0% | 25, 26 |
| Roll timeout / off-seat landing (x < 82 mm) | 1 | 25.0% | 24 |
| Roll execution timeout | 1 | 25.0% | 30 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 24 | 4/22 | Move 5 B2 | `yaw yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 19.5 deg | cube=[0.0608, 0.0017, 0.0286] — [Move 5 B2] ROLL TIMEOUT (closest error=109.2 deg, peak layer twist=4.5 deg, cube=[0.0608, 0.0017, 0.0286] m, hinge=+0.6 deg) |
| 25 | 6/22 | Move 7 B | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.0 deg | last_rel_mm=[-13.6, 3.3, -16.4] — [Move 7 B] Layer left its detent during roll: 45.0 deg |
| 26 | 17/20 | Move 18 U2 | `yaw roll` | Detent slip (>= 45 deg or wrong detent) | 47.1 deg | last_rel_mm=[-5.9, 0.9, -14.2] — [Move 18 U2] Layer left its detent during roll: 47.1 deg |
| 30 | 10/21 | Move 11 B' | `yaw yaw yaw roll` | Roll execution timeout | 29.6 deg | cube=[0.0932, -0.0168, 0.0286] — [Move 11 B'] ROLL TIMEOUT (closest error=85.9 deg, peak layer twist=29.6 deg, cube=[0.0932, -0.0168, 0.0286] m, hinge=-5.1 deg) |
