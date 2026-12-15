# Phase 3b zero-camera

## Summary Metrics
- **Total Seeds**: 50
- **PASS / FAIL**: 49 PASS / 1 FAIL (98.0%)
- **Exit Gate (>= 40/50)**: PASS
- **Cube Drop Events**: 0 (seeds: None)
- **Route Retries**: 0
- **Sim Time (PASS)**: mean=254.65s | median=258.40s | min=177.70s | max=295.65s
- **Kociemba Moves (PASS)**: mean=20.6 | min=16 | max=22
- **Peak Layer Twist (PASS)**: mean=25.6 deg | max=32.3 deg
- **Peak Layer Twist (ALL)**: mean=25.7 deg | max=32.3 deg

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| TurnU execution timeout | 1 | 100.0% | 41 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 41 | 15/21 | Move 16 R2 | `roll` | TurnU execution timeout | 27.5 deg | cube=[0.0944, 0.0053, 0.0286] — [Move 16 R2] TURN U TIMEOUT at turn 2/2 (ang=89.0 deg, cube=[0.0944, 0.0053, 0.0286], palm=[0.095, 0.0, 0.045]) |
