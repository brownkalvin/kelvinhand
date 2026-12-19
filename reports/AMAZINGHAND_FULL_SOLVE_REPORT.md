# AmazingHand full-scramble simulation report

Paths beginning with `logs/` refer to the original robotics workspace and identify artifacts recorded there.

14 December 2026 · Native MuJoCo · Fixed split-cube physics

## Result

The best run verified **1 of 19 planned face moves**. It completed `F'`, then stopped on the roll for `U'` when the free layer twisted **73.7°** out of its magnetic detent. No cube drop occurred in the recorded run. The solver stopped at **13.90 seconds of simulated time** and left the remaining moves uncredited. Recorded attempt (`logs/solve_full_fixed_seed42_attempt_incomplete.mp4`) · Run log (`logs/solve_full_fixed_seed42_attempt.log`)

Across 27 independent forward-only trials and one recorded rerun, the most progress was one completed face move. The earlier 19-move completion used the archived demo settings with per-skill contact changes and state snapshots. This report covers the restored physics. Archived demo log (`logs/solve_full_20move.log`)

## Benchmark and criteria

The benchmark reuses the 20-move scramble from seed 42. The recorded run started with the same scrambled cube in starting orientation 2, which is a whole-cube rotation at setup. Its Kociemba solution was 19 moves.

```text
Scramble: U2 D' F2 U2 R D2 L2 D B' D' R2 L' F2 D' F U' B L D L2
Solution: F' U' F2 U2 B' U' B2 L D' R B' U2 F2 U' F2 L2 D B2 U2
```

- One split-cube contact model and the full set of finger colliders stayed active across yaw, roll, and TurnU. Each run kept its friction and magnet strength fixed. The magnetic torque was applied every 5 ms.
- The solver ran forward from each initial state. The recorded run used no alternate-route retry or state rewind. The model represents one active physical slice and tracks the remaining facelets symbolically. It re-indexes the cube after settled whole-cube rotations to represent the next top slice.
- A face move was credited after the measured hinge reached and settled at the target detent. The controller stopped on uncommanded layer motion crossing the 45° boundary between adjacent detents during reorientation. Full success required the entire Kociemba plan and a solved six-face sticker state.

The recorded run used the 15.7M-step realistic yaw checkpoint, the 5.24M-step warm-start roll checkpoint, and the archived 292M-step TurnU checkpoint. It used a fixed detent coefficient of 0.008 N·m, yaw-first tie-breaking, and the roll checkpoint’s original action scale of 0.50 rad per control step. [Checkpoint paths and interfaces](../docs/AMAZINGHAND_HANDOFF.md)

## Recorded trajectory

| Planned face move | Measured sequence | Result |
| --- | --- | --- |
| 1. `F'` | Yaw in 1.35 s, roll in 5.40 s, then TurnU in 2.20 s. The hinge settled at 89.9° against a 90° target. | Credited |
| 2. `U'` | Two settled yaws in 2.00 s and 1.85 s. The next roll pushed the layer to 73.7° of uncommanded twist. | Stopped before TurnU |
| 3–19 | Execution had already stopped. | Uncredited |

## Trial results

| Independent trials | Runs | Best verified progress | Result |
| --- | ---: | ---: | --- |
| Original starting presentation and roll-first routing | 2 | 0/19 | At 0.006 and 0.008 N·m, the first roll crossed the detent boundary. 0.006 log (`logs/solve_full_fixed_seed42_detent06.log`) · 0.008 log (`logs/solve_full_fixed_seed42_detent08.log`) |
| Original starting presentation and yaw-first routing | 4 | 0/19 | One run timed out on its second yaw. The other three completed both yaws and lost the layer detent during the roll. These runs included the newer 6.55M-step yaw checkpoint. Yaw timeout (`logs/solve_full_fixed_seed42_yaw_first_detent06.log`) · Newer yaw run (`logs/solve_full_fixed_seed42_yaw_first_v2_detent08.log`) |
| Alternate starting presentations of the same scramble | 10 | 1/19 | Four runs completed `F'`, then the next roll dislodged the layer. Representative run (`logs/solve_full_fixed_seed42_orientation02_original_yaw.log`) |
| Smaller roll motor-target increments | 9 | 0/19 | Scales of 0.25–0.40 rad per control step still crossed the layer boundary on move 1 in these trials. Example (`logs/solve_full_fixed_seed42_scale40_ori02_roll.log`) |
| Two longer, preselected routes for move 2 | 2 | 1/19 | Both verified `F'`. In both, move 2 stopped at 80.9° of layer twist during a roll. Four-primitive route (`logs/solve_full_fixed_seed42_orientation02_move2_yaw_roll_yaw_roll.log`) · Five-primitive route (`logs/solve_full_fixed_seed42_orientation02_move2_yaw_roll_roll_yaw_roll.log`) |

The recorded rerun repeated the 1/19 result from the alternate-presentation group. Across all 28 runs, 27 stopped on layer slip during roll and one timed out during yaw. The immediate bottleneck for this benchmark is maintaining the layer detent during whole-cube roll, especially from a grasp inherited from TurnU. The roll checkpoint was trained on the earlier rigid cube contact model. A useful validation target for a split-cube roll policy is repeated `TurnU → roll → TurnU` handoffs with the hinge free.

## Reproduce the recorded run

```bash
cd /home/kelga/robotics
MUJOCO_GL=egl JAX_PLATFORMS=cpu JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
  ./rl_env/bin/python solve_sim.py --random_moves 20 --seed 42 \
  --initial-orientation 2 --prefer-reorientation yaw --k_detent 0.008 \
  --out logs/solve_full_fixed_seed42_replay.mp4
```

For an incomplete result, the solver exits with status 1 and adds `_incomplete` to the output video name.
