# Phase 3b zero-camera

## Summary Metrics
- **Total Seeds**: 50
- **PASS / FAIL**: 0 PASS / 50 FAIL (0.0%)
- **Exit Gate (>= 40/50)**: FAIL
- **Cube Drop Events**: 0 (seeds: None)
- **Route Retries**: 0
- **Peak Layer Twist (ALL)**: mean=28.1 deg | max=47.9 deg

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Yaw reached angle tolerance with off-seat finish | 44 | 88.0% | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 22, 23, 25, 26, 27, 28, 29, 30, 31, 33, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50 |
| Roll timeout / off-seat landing (x < 82 mm) | 2 | 4.0% | 20, 21 |
| Yaw execution timeout | 1 | 2.0% | 19 |
| Yaw timeout in rear palm (x < 64 mm) | 1 | 2.0% | 24 |
| Detent slip (>= 45 deg or wrong detent) | 1 | 2.0% | 32 |
| TurnU execution timeout | 1 | 2.0% | 35 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 2/21 | Move 3 B | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 38.2 deg | cube=[0.0712, 0.0079, 0.0286] — [Move 3 B] YAW TIMEOUT (closest error=13.3 deg, peak layer twist=38.2 deg, cube=[0.0712, 0.0079, 0.0286] m, hinge=+0.0 deg) |
| 2 | 1/21 | Move 2 L2 | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 29.1 deg | cube=[0.0776, 0.008, 0.0286] — [Move 2 L2] YAW TIMEOUT (closest error=17.8 deg, peak layer twist=29.1 deg, cube=[0.0776, 0.008, 0.0286] m, hinge=+0.0 deg) |
| 3 | 4/21 | Move 5 L | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 27.4 deg | cube=[0.0659, 0.0069, 0.0286] — [Move 5 L] YAW TIMEOUT (closest error=7.6 deg, peak layer twist=14.5 deg, cube=[0.0659, 0.0069, 0.0286] m, hinge=+0.0 deg) |
| 4 | 0/21 | Move 1 F' | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 20.2 deg | cube=[0.0724, 0.0086, 0.0286] — [Move 1 F'] YAW TIMEOUT (closest error=11.9 deg, peak layer twist=20.2 deg, cube=[0.0724, 0.0086, 0.0286] m, hinge=+0.0 deg) |
| 5 | 3/21 | Move 4 R | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 28.1 deg | cube=[0.0748, 0.0075, 0.0286] — [Move 4 R] YAW TIMEOUT (closest error=15.6 deg, peak layer twist=26.9 deg, cube=[0.0748, 0.0075, 0.0286] m, hinge=+0.1 deg) |
| 6 | 1/22 | Move 2 B | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 30.4 deg | cube=[0.0726, 0.0086, 0.0286] — [Move 2 B] YAW TIMEOUT (closest error=15.9 deg, peak layer twist=30.4 deg, cube=[0.0726, 0.0086, 0.0286] m, hinge=+0.0 deg) |
| 7 | 0/21 | Move 1 F2 | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 30.3 deg | cube=[0.074, 0.0094, 0.0286] — [Move 1 F2] YAW TIMEOUT (closest error=17.5 deg, peak layer twist=30.3 deg, cube=[0.074, 0.0094, 0.0286] m, hinge=+0.1 deg) |
| 8 | 1/19 | Move 2 B2 | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 28.6 deg | cube=[0.0763, 0.0091, 0.0286] — [Move 2 B2] YAW TIMEOUT (closest error=16.9 deg, peak layer twist=28.6 deg, cube=[0.0763, 0.0091, 0.0286] m, hinge=+0.0 deg) |
| 9 | 1/20 | Move 2 B' | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 27.0 deg | cube=[0.0734, 0.0073, 0.0286] — [Move 2 B'] YAW TIMEOUT (closest error=15.1 deg, peak layer twist=27.0 deg, cube=[0.0734, 0.0073, 0.0286] m, hinge=+0.0 deg) |
| 10 | 1/20 | Move 2 B | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 33.0 deg | cube=[0.0756, 0.0078, 0.0286] — [Move 2 B] YAW TIMEOUT (closest error=16.4 deg, peak layer twist=33.0 deg, cube=[0.0756, 0.0078, 0.0286] m, hinge=+0.0 deg) |
| 11 | 1/21 | Move 2 U2 | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 30.2 deg | cube=[0.0787, 0.0085, 0.0286] — [Move 2 U2] YAW TIMEOUT (closest error=19.4 deg, peak layer twist=30.2 deg, cube=[0.0787, 0.0085, 0.0286] m, hinge=+0.0 deg) |
| 12 | 3/21 | Move 4 F' | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 33.2 deg | cube=[0.0757, 0.008, 0.0286] — [Move 4 F'] YAW TIMEOUT (closest error=17.8 deg, peak layer twist=33.2 deg, cube=[0.0757, 0.008, 0.0286] m, hinge=+0.0 deg) |
| 13 | 1/20 | Move 2 L' | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 21.7 deg | cube=[0.0753, 0.0082, 0.0286] — [Move 2 L'] YAW TIMEOUT (closest error=16.1 deg, peak layer twist=21.7 deg, cube=[0.0753, 0.0082, 0.0286] m, hinge=+0.0 deg) |
| 14 | 0/17 | Move 1 F' | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 20.9 deg | cube=[0.0733, 0.0076, 0.0286] — [Move 1 F'] YAW TIMEOUT (closest error=15.2 deg, peak layer twist=20.9 deg, cube=[0.0733, 0.0076, 0.0286] m, hinge=+0.0 deg) |
| 15 | 1/20 | Move 2 B' | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 22.6 deg | cube=[0.0805, 0.008, 0.0286] — [Move 2 B'] YAW TIMEOUT (closest error=2.9 deg, peak layer twist=22.6 deg, cube=[0.0805, 0.008, 0.0286] m, hinge=+0.0 deg) |
| 16 | 1/21 | Move 2 U | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 25.0 deg | cube=[0.0738, 0.0101, 0.0286] — [Move 2 U] YAW TIMEOUT (closest error=17.2 deg, peak layer twist=25.0 deg, cube=[0.0738, 0.0101, 0.0286] m, hinge=+0.0 deg) |
| 17 | 1/20 | Move 2 B | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 32.4 deg | cube=[0.0737, 0.0075, 0.0286] — [Move 2 B] YAW TIMEOUT (closest error=15.5 deg, peak layer twist=32.4 deg, cube=[0.0737, 0.0075, 0.0286] m, hinge=+0.0 deg) |
| 18 | 2/21 | Move 3 U' | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 29.4 deg | cube=[0.0748, 0.0076, 0.0286] — [Move 3 U'] YAW TIMEOUT (closest error=16.9 deg, peak layer twist=29.4 deg, cube=[0.0748, 0.0076, 0.0286] m, hinge=+0.0 deg) |
| 19 | 3/22 | Move 4 D | `yaw yaw roll` | Yaw execution timeout | 30.6 deg | cube=[0.0789, 0.0089, 0.0286] — [Move 4 D] YAW TIMEOUT (closest error=22.1 deg, peak layer twist=30.6 deg, cube=[0.0789, 0.0089, 0.0286] m, hinge=+0.0 deg) |
| 20 | 0/21 | Move 1 D | `roll roll` | Roll timeout / off-seat landing (x < 82 mm) | 22.8 deg | cube=[0.0472, 0.0162, 0.0288] — [Move 1 D] ROLL TIMEOUT (closest error=64.2 deg, peak layer twist=10.8 deg, cube=[0.0472, 0.0162, 0.0288] m, hinge=+0.0 deg) |
| 21 | 0/21 | Move 1 D2 | `roll roll` | Roll timeout / off-seat landing (x < 82 mm) | 20.2 deg | cube=[0.0573, 0.0128, 0.0285] — [Move 1 D2] ROLL TIMEOUT (closest error=80.4 deg, peak layer twist=17.7 deg, cube=[0.0573, 0.0128, 0.0285] m, hinge=+6.1 deg) |
| 22 | 0/21 | Move 1 F' | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 27.3 deg | cube=[0.0728, 0.0064, 0.0286] — [Move 1 F'] YAW TIMEOUT (closest error=14.1 deg, peak layer twist=27.3 deg, cube=[0.0728, 0.0064, 0.0286] m, hinge=+0.1 deg) |
| 23 | 1/21 | Move 2 B' | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 23.4 deg | cube=[0.079, 0.0079, 0.0286] — [Move 2 B'] YAW TIMEOUT (closest error=0.3 deg, peak layer twist=23.4 deg, cube=[0.079, 0.0079, 0.0286] m, hinge=+0.0 deg) |
| 24 | 4/22 | Move 5 B2 | `yaw yaw yaw roll` | Yaw timeout in rear palm (x < 64 mm) | 26.3 deg | cube=[0.0617, 0.0077, 0.0286] — [Move 5 B2] YAW TIMEOUT (closest error=8.5 deg, peak layer twist=13.1 deg, cube=[0.0617, 0.0077, 0.0286] m, hinge=+0.0 deg) |
| 25 | 2/22 | Move 3 B' | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 25.2 deg | cube=[0.0792, 0.0109, 0.0286] — [Move 3 B'] YAW TIMEOUT (closest error=19.4 deg, peak layer twist=21.7 deg, cube=[0.0792, 0.0109, 0.0286] m, hinge=+0.0 deg) |
| 26 | 0/20 | Move 1 F' | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 32.4 deg | cube=[0.0757, 0.0082, 0.0286] — [Move 1 F'] YAW TIMEOUT (closest error=17.0 deg, peak layer twist=32.4 deg, cube=[0.0757, 0.0082, 0.0286] m, hinge=+0.1 deg) |
| 27 | 3/21 | Move 4 B2 | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 23.9 deg | cube=[0.0776, 0.0087, 0.0286] — [Move 4 B2] YAW TIMEOUT (closest error=19.0 deg, peak layer twist=23.9 deg, cube=[0.0776, 0.0087, 0.0286] m, hinge=+0.0 deg) |
| 28 | 1/21 | Move 2 F' | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 29.0 deg | cube=[0.0742, 0.0086, 0.0286] — [Move 2 F'] YAW TIMEOUT (closest error=16.3 deg, peak layer twist=29.0 deg, cube=[0.0742, 0.0086, 0.0286] m, hinge=+0.0 deg) |
| 29 | 0/20 | Move 1 L | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 26.8 deg | cube=[0.0708, 0.0064, 0.0286] — [Move 1 L] YAW TIMEOUT (closest error=12.3 deg, peak layer twist=26.8 deg, cube=[0.0708, 0.0064, 0.0286] m, hinge=+0.0 deg) |
| 30 | 0/21 | Move 1 F | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 33.1 deg | cube=[0.0711, 0.0064, 0.0286] — [Move 1 F] YAW TIMEOUT (closest error=12.1 deg, peak layer twist=33.1 deg, cube=[0.0711, 0.0064, 0.0286] m, hinge=+0.0 deg) |
| 31 | 2/20 | Move 3 F | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 29.6 deg | cube=[0.0703, 0.0127, 0.0286] — [Move 3 F] YAW TIMEOUT (closest error=16.2 deg, peak layer twist=20.4 deg, cube=[0.0703, 0.0127, 0.0286] m, hinge=+0.0 deg) |
| 32 | 1/20 | Move 2 D2 | `roll` | Detent slip (>= 45 deg or wrong detent) | 47.9 deg | last_rel_mm=[-13.1, 1.9, -16.4] — [Move 2 D2] Layer left its detent during roll: 47.9 deg |
| 33 | 0/20 | Move 1 F' | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 21.8 deg | cube=[0.0674, 0.0089, 0.0286] — [Move 1 F'] YAW TIMEOUT (closest error=8.4 deg, peak layer twist=21.8 deg, cube=[0.0674, 0.0089, 0.0286] m, hinge=+0.0 deg) |
| 34 | 0/22 | Move 1 F2 | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 22.8 deg | cube=[0.0768, 0.0083, 0.0286] — [Move 1 F2] YAW TIMEOUT (closest error=18.6 deg, peak layer twist=22.8 deg, cube=[0.0768, 0.0083, 0.0286] m, hinge=+0.2 deg) |
| 35 | 2/22 | Move 3 L2 | `roll roll` | TurnU execution timeout | 26.4 deg | cube=[0.0738, 0.0174, 0.0286] — [Move 3 L2] TURN U TIMEOUT at turn 2/2 (ang=89.4 deg, cube=[0.0738, 0.0174, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 36 | 3/21 | Move 4 B | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 30.7 deg | cube=[0.0753, 0.011, 0.0286] — [Move 4 B] YAW TIMEOUT (closest error=17.3 deg, peak layer twist=16.1 deg, cube=[0.0753, 0.011, 0.0286] m, hinge=+0.0 deg) |
| 37 | 1/20 | Move 2 R' | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 26.2 deg | cube=[0.0737, 0.0082, 0.0286] — [Move 2 R'] YAW TIMEOUT (closest error=14.3 deg, peak layer twist=26.2 deg, cube=[0.0737, 0.0082, 0.0286] m, hinge=+0.0 deg) |
| 38 | 0/21 | Move 1 B | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 26.4 deg | cube=[0.0688, 0.0096, 0.0286] — [Move 1 B] YAW TIMEOUT (closest error=9.9 deg, peak layer twist=26.4 deg, cube=[0.0688, 0.0096, 0.0286] m, hinge=+0.0 deg) |
| 39 | 2/21 | Move 3 U' | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 25.5 deg | cube=[0.074, 0.0085, 0.0286] — [Move 3 U'] YAW TIMEOUT (closest error=17.1 deg, peak layer twist=25.5 deg, cube=[0.074, 0.0085, 0.0286] m, hinge=+0.0 deg) |
| 40 | 1/16 | Move 2 L' | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 27.6 deg | cube=[0.0755, 0.008, 0.0286] — [Move 2 L'] YAW TIMEOUT (closest error=17.2 deg, peak layer twist=27.6 deg, cube=[0.0755, 0.008, 0.0286] m, hinge=+0.0 deg) |
| 41 | 0/21 | Move 1 F2 | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 28.1 deg | cube=[0.0757, 0.0089, 0.0286] — [Move 1 F2] YAW TIMEOUT (closest error=16.3 deg, peak layer twist=28.1 deg, cube=[0.0757, 0.0089, 0.0286] m, hinge=+0.0 deg) |
| 42 | 0/19 | Move 1 L | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 22.2 deg | cube=[0.0729, 0.0083, 0.0286] — [Move 1 L] YAW TIMEOUT (closest error=12.8 deg, peak layer twist=22.2 deg, cube=[0.0729, 0.0083, 0.0286] m, hinge=+0.0 deg) |
| 43 | 2/21 | Move 3 U | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 28.3 deg | cube=[0.0709, 0.0069, 0.0286] — [Move 3 U] YAW TIMEOUT (closest error=13.7 deg, peak layer twist=28.3 deg, cube=[0.0709, 0.0069, 0.0286] m, hinge=+0.0 deg) |
| 44 | 1/22 | Move 2 B2 | `yaw yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 37.2 deg | cube=[0.075, 0.0075, 0.0286] — [Move 2 B2] YAW TIMEOUT (closest error=15.4 deg, peak layer twist=37.2 deg, cube=[0.075, 0.0075, 0.0286] m, hinge=+0.0 deg) |
| 45 | 1/21 | Move 2 F | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 20.5 deg | cube=[0.0729, 0.0093, 0.0286] — [Move 2 F] YAW TIMEOUT (closest error=14.0 deg, peak layer twist=20.5 deg, cube=[0.0729, 0.0093, 0.0286] m, hinge=+0.0 deg) |
| 46 | 0/21 | Move 1 L | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 35.7 deg | cube=[0.0729, 0.0095, 0.0286] — [Move 1 L] YAW TIMEOUT (closest error=14.6 deg, peak layer twist=35.7 deg, cube=[0.0729, 0.0095, 0.0286] m, hinge=+0.0 deg) |
| 47 | 1/20 | Move 2 U | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 31.5 deg | cube=[0.0747, 0.0068, 0.0286] — [Move 2 U] YAW TIMEOUT (closest error=15.0 deg, peak layer twist=31.5 deg, cube=[0.0747, 0.0068, 0.0286] m, hinge=+0.0 deg) |
| 48 | 1/21 | Move 2 F | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 22.2 deg | cube=[0.0682, 0.0068, 0.0286] — [Move 2 F] YAW TIMEOUT (closest error=10.8 deg, peak layer twist=22.2 deg, cube=[0.0682, 0.0068, 0.0286] m, hinge=-0.0 deg) |
| 49 | 2/21 | Move 3 F2 | `yaw roll` | Yaw reached angle tolerance with off-seat finish | 31.1 deg | cube=[0.0742, 0.007, 0.0286] — [Move 3 F2] YAW TIMEOUT (closest error=14.8 deg, peak layer twist=31.1 deg, cube=[0.0742, 0.007, 0.0286] m, hinge=+0.1 deg) |
| 50 | 1/21 | Move 2 L | `yaw yaw roll` | Yaw reached angle tolerance with off-seat finish | 36.0 deg | cube=[0.0747, 0.0072, 0.0286] — [Move 2 L] YAW TIMEOUT (closest error=15.2 deg, peak layer twist=36.0 deg, cube=[0.0747, 0.0072, 0.0286] m, hinge=-0.0 deg) |
