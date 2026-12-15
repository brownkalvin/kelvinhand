# Phase 2 Unmodified Realistic 50-Seed Benchmark Audit

## Summary Metrics
- **Total Seeds**: 50
- **PASS / FAIL**: 0 PASS / 50 FAIL (0.0%)
- **Exit Gate (>= 80% / >= 40/50)**: FAIL
- **Moves Verified Before Failure**: mean=3.06 moves
- **Cube Drop Events**: 0 (seeds: None)
- **Peak Layer Twist (ALL)**: mean=33.2 deg | max=61.0 deg

## Mechanical Breakdown (6 Categories + Sub-Modes)

| Category / Sub-Mode | Count | Share | Seeds | Mechanical Root Cause |
|---|---:|---:|---|---|
| **1. Cube off-seat before TurnU** | **23** | **46.0%** | | |
| - *Gate mismatch (`NO RELAX`, `xy` 12.3–13.0 mm)* | 7 | 14.0% | 17, 25, 29, 35, 42, 48, 50 | `turn_seat_xy_mm = 12.0` mm is tighter than `Roll90Real` / `FlipYawReal` terminal seat distribution (`12.3–13.0` mm) |
| - *Relax pullback (`dx` -2.3 to -3.4 mm)* | 8 | 16.0% | 3, 6, 11, 12, 27, 31, 32, 39 | `WRIST_ROLL_TURN_RELAX_STEPS = 4` on single-roll `x < 82 mm` pulls `d.ctrl -> home_ctrl`, dragging cube from `x ~ 85 mm` back to `x ~ 82 mm` (`xy` 12.6–14.1 mm) |
| - *Relax cradle collapse (`dx` -12.6 to -15.6 mm)* | 8 | 16.0% | 5, 8, 19, 21, 24, 36, 41, 43 | `WRIST_ROLL_TURN_RELAX_STEPS = 4` collapses finger cradle supporting perched cubes (`z ~ 33–40 mm` -> `~28–29 mm`, `x ~ 83–87 mm` -> `~68–74 mm`, `xy` 22.3–27.9 mm) |
| **2. TURN U TIMEOUT** | **11** | **22.0%** | 7, 9, 13, 16, 18, 34, 37, 45, 46, 47, 49 | One-shot `holding_at_detent` latch freezes `d.ctrl` after 6 `in_win` steps even if passive detent fails to settle within `DETENT_SETTLE_ANGLE` (`ang=90.0 deg` timeouts on 7, 49), or saturated/offset entry (`x ~ 67–83 mm`, `y ~ -14.6 to +5.4 mm`) stalls rotation |
| **3. YAW TIMEOUT** | **10** | **20.0%** | 4, 10, 15, 20, 22, 23, 28, 30, 40, 44 | Full 10-step `yaw_relax_steps` (`d.ctrl -> home_ctrl`) after `TurnU` (where `hand_q[0] ~ 1.57` rad) kicks cube back into the `x ~ 54–60 mm, y ~ 15–16 mm` dead zone (`closest error ~ 96–107 deg`) |
| **4. Roll detent slip** | **3** | **6.0%** | 2, 26, 33 | `Layer left its detent during roll` (`46.0–61.0 deg` >= 45 deg) when `Roll90Real` starts off-center (`y ~ 10–16 mm` after Yaw or `x ~ 92.6 mm` in `roll roll`) and finger contact torques the unlocked `layer_hinge` |
| **5. ROLL TIMEOUT** | **2** | **4.0%** | 1, 14 | Seed 1: off-seat palm landing (`x = 76.5 mm < 82 mm`, `closest error = 80.1 deg`); Seed 14: orientation converged (`closest error = 4.0 deg`) but blocked by `ROLL_SETTLE_MAX_Y_OFFSET = 5.0 mm` (`y = -7.2 mm`, `x = 116.2 mm`) |
| **6. TurnU detent overshoot** | **1** | **2.0%** | 38 | `Layer passed the intended detent: 136.9 deg for target 90 deg` during TurnU torque application |

## Workstream B Reward-Shaping Recommendations (RL Training)
1. **Roll (`CubeRoll90Real`)**:
   - Penalize `layer_hinge` twist velocity and excursion (`|qpos[layer_hinge]| > 15 deg`) to suppress detent slips (3/50) during high-torque roll transitions, especially when starting from post-Yaw off-center seats (`y ~ 10–16 mm`) or `roll roll` transitions.
   - Add terminal palm-centering reward (`x in [85, 105] mm`, `|y| < 6 mm`) with low finger-torque / near-neutral `hand_q` posture at completion so `Roll` does not depend on aggressive post-roll `home_ctrl` relax.
2. **Yaw (`CubeFlipYawReal`)**:
   - Expand initial-state randomization to include post-TurnU hand poses (saturated `hand_q[0] ~ 1.57`, cube at `x ~ 75–85 mm`) and slightly offset seats (`x ~ 60–80 mm`, `y ~ 0–16 mm`) so Yaw can recover from `TurnU -> Yaw` transitions without sliding into the `x ~ 59 mm` dead zone.
   - Shape terminal XY centering (`x >= 83 mm`, `|y| <= 8 mm`) and penalize large `y` drift so `Yaw -> Roll` starts near the palm centerline.
3. **TurnU (`CubeTurnUReal`)**:
   - Train multi-turn continuity and joint de-saturation: randomize initial `hand_q` with realistic post-Roll/post-TurnU joint limits (`~1.57 rad`) and cube offsets (`xy <= 16 mm`, `z >= 28 mm`), rewarding both `+90 deg` detent settle (`|u_ang - 90 deg| < 2.5 deg`, `|u_vel| < 0.35 rad/s`) and overshoot damping (`u_ang <= 105 deg`) to eliminate `90 deg` stalls and `137 deg` overshoots.


## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Off-seat / TurnU handoff rejection | 23 | 46.0% | 3, 5, 6, 8, 11, 12, 17, 19, 21, 24, 25, 27, 29, 31, 32, 35, 36, 39, 41, 42, 43, 48, 50 |
| TurnU execution timeout | 11 | 22.0% | 7, 9, 13, 16, 18, 34, 37, 45, 46, 47, 49 |
| Yaw execution timeout | 10 | 20.0% | 4, 10, 15, 20, 22, 23, 28, 30, 40, 44 |
| Detent slip (>= 45 deg or wrong detent) | 4 | 8.0% | 2, 26, 33, 38 |
| Roll timeout / off-seat landing (x < 82 mm) | 1 | 2.0% | 1 |
| Roll execution timeout | 1 | 2.0% | 14 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 4/21 | Move 5 B | `yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 31.9 deg | cube=[0.0765, 0.0087, 0.0313] — [Move 5 B] ROLL TIMEOUT (closest error=80.1 deg; peak layer twist=31.9 deg; cube=[0.0765; 0.0087; 0.0313] m; hinge=-11.7 deg) |
| 2 | 6/21 | Move 7 D' | `yaw roll` | Detent slip (>= 45 deg or wrong detent) | 46.0 deg | last_rel_mm=[-16.4, 16.0, -15.7] — [Move 7 D'] Layer left its detent during roll: 46.0 deg |
| 3 | 2/21 | Move 3 L' | `roll` | Off-seat / TurnU handoff rejection | 30.1 deg | xy=13.1 mm, dz=-13.1 mm — [Move 3 L'] Cube off-seat before TurnU (xy=13.1 mm; dz=-13.1 mm) |
| 4 | 3/21 | Move 4 L' | `yaw yaw yaw roll` | Yaw execution timeout | 35.8 deg | cube=[0.0599, 0.016, 0.0286] — [Move 4 L'] YAW TIMEOUT (closest error=99.4 deg; peak layer twist=35.8 deg; cube=[0.0599; 0.016; 0.0286] m; hinge=+0.0 deg) |
| 5 | 2/21 | Move 3 D' | `roll` | Off-seat / TurnU handoff rejection | 33.1 deg | xy=27.5 mm, dz=-16.3 mm — [Move 3 D'] Cube off-seat before TurnU (xy=27.5 mm; dz=-16.3 mm) |
| 6 | 8/22 | Move 9 F' | `roll` | Off-seat / TurnU handoff rejection | 34.2 deg | xy=12.6 mm, dz=-12.9 mm — [Move 9 F'] Cube off-seat before TurnU (xy=12.6 mm; dz=-12.9 mm) |
| 7 | 1/21 | Move 2 L2 | `yaw roll` | TurnU execution timeout | 31.5 deg | cube=[0.0797, -0.0126, 0.0286] — [Move 2 L2] TURN U TIMEOUT at turn 2/2 (ang=90.0 deg; cube=[0.0797; -0.0126; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 8 | 3/19 | Move 4 F2 | `roll` | Off-seat / TurnU handoff rejection | 31.0 deg | xy=22.3 mm, dz=-16.7 mm — [Move 4 F2] Cube off-seat before TurnU (xy=22.3 mm; dz=-16.7 mm) |
| 9 | 1/20 | Move 2 B' | `yaw yaw yaw roll` | TurnU execution timeout | 27.6 deg | cube=[0.0808, -0.0127, 0.0286] — [Move 2 B'] TURN U TIMEOUT at turn 1/1 (ang=0.0 deg; cube=[0.0808; -0.0127; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 10 | 3/20 | Move 4 U2 | `yaw yaw yaw roll` | Yaw execution timeout | 26.1 deg | cube=[0.0593, 0.0154, 0.0286] — [Move 4 U2] YAW TIMEOUT (closest error=99.8 deg; peak layer twist=5.7 deg; cube=[0.0593; 0.0154; 0.0286] m; hinge=+0.0 deg) |
| 11 | 5/21 | Move 6 F' | `roll` | Off-seat / TurnU handoff rejection | 28.4 deg | xy=13.0 mm, dz=-13.2 mm — [Move 6 F'] Cube off-seat before TurnU (xy=13.0 mm; dz=-13.2 mm) |
| 12 | 1/21 | Move 2 R | `roll` | Off-seat / TurnU handoff rejection | 30.4 deg | xy=12.8 mm, dz=-13.0 mm — [Move 2 R] Cube off-seat before TurnU (xy=12.8 mm; dz=-13.0 mm) |
| 13 | 2/20 | Move 3 U' | `yaw yaw roll` | TurnU execution timeout | 27.5 deg | cube=[0.0666, 0.0002, 0.0286] — [Move 3 U'] TURN U TIMEOUT at turn 1/1 (ang=-7.5 deg; cube=[0.0666; 0.0002; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 14 | 4/17 | Move 5 L2 | `roll` | Roll execution timeout | 32.1 deg | cube=[0.1162, -0.0072, 0.0285] — [Move 5 L2] ROLL TIMEOUT (closest error=4.0 deg; peak layer twist=29.0 deg; cube=[0.1162; -0.0072; 0.0285] m; hinge=+2.2 deg) |
| 15 | 3/20 | Move 4 B | `yaw yaw roll` | Yaw execution timeout | 35.9 deg | cube=[0.0599, 0.0153, 0.0286] — [Move 4 B] YAW TIMEOUT (closest error=105.8 deg; peak layer twist=4.6 deg; cube=[0.0599; 0.0153; 0.0286] m; hinge=+0.0 deg) |
| 16 | 3/21 | Move 4 B' | `yaw roll` | TurnU execution timeout | 34.0 deg | cube=[0.0771, -0.0123, 0.0286] — [Move 4 B'] TURN U TIMEOUT at turn 1/1 (ang=0.0 deg; cube=[0.0771; -0.0123; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 17 | 1/20 | Move 2 B | `yaw yaw yaw roll` | Off-seat / TurnU handoff rejection | 26.4 deg | xy=12.5 mm, dz=-4.9 mm — [Move 2 B] Cube off-seat before TurnU (xy=12.5 mm; dz=-4.9 mm) |
| 18 | 2/21 | Move 3 U' | `yaw yaw roll` | TurnU execution timeout | 31.1 deg | cube=[0.08, -0.0146, 0.0286] — [Move 3 U'] TURN U TIMEOUT at turn 1/1 (ang=0.0 deg; cube=[0.08; -0.0146; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 19 | 2/22 | Move 3 L | `roll` | Off-seat / TurnU handoff rejection | 30.6 deg | xy=22.3 mm, dz=-15.8 mm — [Move 3 L] Cube off-seat before TurnU (xy=22.3 mm; dz=-15.8 mm) |
| 20 | 3/21 | Move 4 L' | `yaw yaw yaw roll` | Yaw execution timeout | 32.0 deg | cube=[0.07, 0.0037, 0.0286] — [Move 4 L'] YAW TIMEOUT (closest error=13.8 deg; peak layer twist=26.4 deg; cube=[0.07; 0.0037; 0.0286] m; hinge=+3.6 deg) |
| 21 | 1/21 | Move 2 L' | `roll` | Off-seat / TurnU handoff rejection | 32.3 deg | xy=23.0 mm, dz=-15.8 mm — [Move 2 L'] Cube off-seat before TurnU (xy=23.0 mm; dz=-15.8 mm) |
| 22 | 3/21 | Move 4 R' | `yaw roll` | Yaw execution timeout | 36.6 deg | cube=[0.0588, 0.0163, 0.0286] — [Move 4 R'] YAW TIMEOUT (closest error=99.4 deg; peak layer twist=36.6 deg; cube=[0.0588; 0.0163; 0.0286] m; hinge=+0.0 deg) |
| 23 | 3/21 | Move 4 R' | `yaw yaw yaw roll` | Yaw execution timeout | 27.1 deg | cube=[0.0597, 0.0156, 0.0286] — [Move 4 R'] YAW TIMEOUT (closest error=106.6 deg; peak layer twist=4.6 deg; cube=[0.0597; 0.0156; 0.0286] m; hinge=+0.0 deg) |
| 24 | 7/22 | Move 8 R' | `roll` | Off-seat / TurnU handoff rejection | 31.1 deg | xy=26.0 mm, dz=-16.5 mm — [Move 8 R'] Cube off-seat before TurnU (xy=26.0 mm; dz=-16.5 mm) |
| 25 | 1/22 | Move 2 D' | `roll roll` | Off-seat / TurnU handoff rejection | 31.1 deg | xy=12.3 mm, dz=-3.2 mm — [Move 2 D'] Cube off-seat before TurnU (xy=12.3 mm; dz=-3.2 mm) |
| 26 | 3/20 | Move 4 D2 | `roll roll` | Detent slip (>= 45 deg or wrong detent) | 61.0 deg | last_rel_mm=[-2.4, -2.9, -11.2] — [Move 4 D2] Layer left its detent during roll: 61.0 deg |
| 27 | 1/21 | Move 2 R' | `roll` | Off-seat / TurnU handoff rejection | 29.6 deg | xy=14.1 mm, dz=-14.5 mm — [Move 2 R'] Cube off-seat before TurnU (xy=14.1 mm; dz=-14.5 mm) |
| 28 | 6/21 | Move 7 U | `yaw yaw roll` | Yaw execution timeout | 36.6 deg | cube=[0.0602, 0.0155, 0.0286] — [Move 7 U] YAW TIMEOUT (closest error=97.9 deg; peak layer twist=36.6 deg; cube=[0.0602; 0.0155; 0.0286] m; hinge=+0.0 deg) |
| 29 | 3/20 | Move 4 L' | `roll roll` | Off-seat / TurnU handoff rejection | 33.9 deg | xy=12.4 mm, dz=-7.3 mm — [Move 4 L'] Cube off-seat before TurnU (xy=12.4 mm; dz=-7.3 mm) |
| 30 | 2/21 | Move 3 R2 | `yaw yaw yaw roll` | Yaw execution timeout | 30.3 deg | cube=[0.0555, 0.0155, 0.0286] — [Move 3 R2] YAW TIMEOUT (closest error=96.2 deg; peak layer twist=4.6 deg; cube=[0.0555; 0.0155; 0.0286] m; hinge=+0.0 deg) |
| 31 | 1/20 | Move 2 R | `roll` | Off-seat / TurnU handoff rejection | 30.4 deg | xy=12.8 mm, dz=-13.0 mm — [Move 2 R] Cube off-seat before TurnU (xy=12.8 mm; dz=-13.0 mm) |
| 32 | 1/20 | Move 2 D2 | `roll` | Off-seat / TurnU handoff rejection | 34.7 deg | xy=12.7 mm, dz=-13.2 mm — [Move 2 D2] Cube off-seat before TurnU (xy=12.7 mm; dz=-13.2 mm) |
| 33 | 3/20 | Move 4 L | `yaw roll` | Detent slip (>= 45 deg or wrong detent) | 55.3 deg | last_rel_mm=[-4.6, 10.1, -15.4] — [Move 4 L] Layer left its detent during roll: 55.3 deg |
| 34 | 1/22 | Move 2 R2 | `yaw yaw yaw roll` | TurnU execution timeout | 38.6 deg | cube=[0.083, 0.0053, 0.0301] — [Move 2 R2] TURN U TIMEOUT at turn 1/2 (ang=22.3 deg; cube=[0.083; 0.0053; 0.0301]; palm=[0.095; 0.0; 0.045]) |
| 35 | 2/22 | Move 3 L2 | `roll roll` | Off-seat / TurnU handoff rejection | 33.1 deg | xy=13.0 mm, dz=-4.2 mm — [Move 3 L2] Cube off-seat before TurnU (xy=13.0 mm; dz=-4.2 mm) |
| 36 | 2/21 | Move 3 L | `roll` | Off-seat / TurnU handoff rejection | 33.1 deg | xy=23.7 mm, dz=-17.1 mm — [Move 3 L] Cube off-seat before TurnU (xy=23.7 mm; dz=-17.1 mm) |
| 37 | 1/20 | Move 2 R' | `yaw yaw roll` | TurnU execution timeout | 27.0 deg | cube=[0.0748, -0.001, 0.0286] — [Move 2 R'] TURN U TIMEOUT at turn 1/1 (ang=96.7 deg; cube=[0.0748; -0.001; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 38 | 4/21 | Move 5 U' | `yaw roll` | Detent slip (>= 45 deg or wrong detent) | 35.3 deg | last_rel_mm=[-7.2, 1.3, -12.1] — [Move 5 U'] Layer passed the intended detent: 136.9 deg for target 90 deg |
| 39 | 1/21 | Move 2 R' | `roll` | Off-seat / TurnU handoff rejection | 29.6 deg | xy=14.1 mm, dz=-14.5 mm — [Move 2 R'] Cube off-seat before TurnU (xy=14.1 mm; dz=-14.5 mm) |
| 40 | 9/16 | Move 10 L | `yaw yaw yaw roll` | Yaw execution timeout | 32.9 deg | cube=[0.0602, 0.0148, 0.0286] — [Move 10 L] YAW TIMEOUT (closest error=97.3 deg; peak layer twist=4.7 deg; cube=[0.0602; 0.0148; 0.0286] m; hinge=+0.0 deg) |
| 41 | 3/21 | Move 4 F | `roll` | Off-seat / TurnU handoff rejection | 32.4 deg | xy=27.9 mm, dz=-17.1 mm — [Move 4 F] Cube off-seat before TurnU (xy=27.9 mm; dz=-17.1 mm) |
| 42 | 6/19 | Move 7 U' | `yaw roll` | Off-seat / TurnU handoff rejection | 33.9 deg | xy=12.4 mm, dz=-6.2 mm — [Move 7 U'] Cube off-seat before TurnU (xy=12.4 mm; dz=-6.2 mm) |
| 43 | 4/21 | Move 5 D' | `roll` | Off-seat / TurnU handoff rejection | 36.2 deg | xy=27.8 mm, dz=-16.4 mm — [Move 5 D'] Cube off-seat before TurnU (xy=27.8 mm; dz=-16.4 mm) |
| 44 | 6/22 | Move 7 U | `yaw yaw yaw roll` | Yaw execution timeout | 36.3 deg | cube=[0.0536, 0.0068, 0.0286] — [Move 7 U] YAW TIMEOUT (closest error=21.1 deg; peak layer twist=11.1 deg; cube=[0.0536; 0.0068; 0.0286] m; hinge=-0.0 deg) |
| 45 | 2/21 | Move 3 B | `roll roll` | TurnU execution timeout | 30.6 deg | cube=[0.0813, 0.0054, 0.031] — [Move 3 B] TURN U TIMEOUT at turn 2/3 (ang=109.7 deg; cube=[0.0813; 0.0054; 0.031]; palm=[0.095; 0.0; 0.045]) |
| 46 | 2/21 | Move 3 L' | `yaw yaw roll` | TurnU execution timeout | 33.9 deg | cube=[0.0776, -0.0142, 0.0286] — [Move 3 L'] TURN U TIMEOUT at turn 1/1 (ang=0.0 deg; cube=[0.0776; -0.0142; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 47 | 2/20 | Move 3 F | `yaw yaw yaw roll` | TurnU execution timeout | 26.9 deg | cube=[0.079, -0.0122, 0.0286] — [Move 3 F] TURN U TIMEOUT at turn 1/3 (ang=0.0 deg; cube=[0.079; -0.0122; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 48 | 8/21 | Move 9 B2 | `roll roll` | Off-seat / TurnU handoff rejection | 34.8 deg | xy=12.3 mm, dz=-6.2 mm — [Move 9 B2] Cube off-seat before TurnU (xy=12.3 mm; dz=-6.2 mm) |
| 49 | 3/21 | Move 4 B2 | `roll roll` | TurnU execution timeout | 29.6 deg | cube=[0.0781, -0.0128, 0.0286] — [Move 4 B2] TURN U TIMEOUT at turn 2/2 (ang=90.0 deg; cube=[0.0781; -0.0128; 0.0286]; palm=[0.095; 0.0; 0.045]) |
| 50 | 3/21 | Move 4 L | `yaw yaw roll` | Off-seat / TurnU handoff rejection | 32.0 deg | xy=13.0 mm, dz=-4.8 mm — [Move 4 L] Cube off-seat before TurnU (xy=13.0 mm; dz=-4.8 mm) |
