# Gate 2 Sprint 6

| Phase | Status |
|---|---|
| 1 · Clockwise TurnU curriculum | FAILED |
| 2 · Roll anti-slip polish | FAILED |
| 3 · Composed stress matrix | SKIPPED |
| 4 · Full exit gates and promotion | NOT_STARTED |
| 5 · Production export | NOT_STARTED |
| 6 · Official SIL and archival | NOT_STARTED |

Run on the host for CUDA and CPU checkpoint restoration. Completed training and result rows are reused.

```bash
cd /home/kelga/robotics
./rl_env/bin/python -u run_gate2_sprint6.py run >> logs/gate2_sprint6_driver.log 2>&1
```

The clockwise reset bank has 592 existing settled 68-DOF entries covering 78.14–97.98 mm. The rollout uses a −1 command feature and signed progress, braking, and the −105° terminal overshoot boundary. The Roll trial uses the original −22.0 slice-twist weight multiplied by 1.20. The observed incumbent is 11/20 with zero drops and retries.

A Kociemba solve uses the inverse of the entered scramble. The requested scramble `U'` gives a standard `U` solution, which this solver encodes as three positive physical quarter-turns. The clockwise checkpoint replaces that count with one negative turn. Scramble `U` instead exercises the existing single positive actor.

Resume with `cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_sprint6.py run`. Trainer log `/home/kelga/robotics/logs/gate2_sprint6/turn_stage1/training.log`.

The host Warp smoke passed with shape 16×54, finite observations, a −1 command, and a −1.5707964 rad target. Stage 1 checkpoint directory is `/home/kelga/robotics/logs/AmazingHandCubeTurnU_NegReal-20261216-112745-turnU_neg_stage1_15m/checkpoints`. Training log is `/home/kelga/robotics/logs/gate2_sprint6/turn_stage1/training.log`.

The export utility supports the four Sprint 6 roles and records SHA-256 for each artifact. The standalone SIL accepts a clockwise TurnU actor and arms a signed Hall target. The targeted test confirmed Hall events for both signs and that the SIL import loads no JAX, Brax, or Flax. These do not count as production export or official SIL acceptance.

## Clockwise TurnU Stage 1

- `/home/kelga/robotics/logs/AmazingHandCubeTurnU_NegReal-20261216-112745-turnU_neg_stage1_15m/checkpoints/000005242880` 0/128, 1 drops, 0 overshoots, mean finish x None m.
- `/home/kelga/robotics/logs/AmazingHandCubeTurnU_NegReal-20261216-112745-turnU_neg_stage1_15m/checkpoints/000010485760` 0/128, 0 drops, 0 overshoots, mean finish x None m.
- `/home/kelga/robotics/logs/AmazingHandCubeTurnU_NegReal-20261216-112745-turnU_neg_stage1_15m/checkpoints/000015728640` 0/128, 1 drops, 0 overshoots, mean finish x None m.

Stage 2 is gated on at least 110/128 single turns, zero drops and zero overshoots.

Resume with `cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_sprint6.py run`. Trainer log `/home/kelga/robotics/logs/gate2_sprint6/roll/training.log`.

## Independent checks while Roll trains

Roll Stage 3D run directory is `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m`, with trainer log `logs/gate2_sprint6/roll/training.log`.

In `logs/gate2_sprint6_signed_dispatch.log`, scramble `U'` dispatched a single clockwise quarter-turn. The unqualified checkpoint timed out at 0.0° with the cube still at 87.6 mm and zero drops. The equivalent zero-JAX reference SIL also timed out with no negative Hall event, averaged 0.0553 ms across 200 policy calls, and recorded zero drops. These are diagnostics, separate from official acceptance.

The reference four-policy export is `/home/kelga/robotics/logs/gate2_sprint6_reference_export/`. Its `validation.json` records the source paths, SHA-256 values, 100-observation parity, and latencies. Maximum error was 1.461e-6; mean latencies ranged from 0.0292 to 0.0594 ms. Production model paths have not been populated.

## Roll Stage 3D

- `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/checkpoints/000005242880` 124/128, 0 drops, 51.07° peak.
- `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/checkpoints/000010485760` 125/128, 0 drops, 32.67° peak.
- `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/checkpoints/000015728640` 124/128, 0 drops, 30.21° peak.

The composed matrix requires a qualified delayed clockwise TurnU checkpoint.

## Sprint 6 exit

Neither new policy passed its isolated gate. Clockwise Stage 1 trained 15,728,640 transitions and each saved checkpoint scored 0/128. The deterministic one-move diagnostic verified a single attempted negative turn, with a 0.0° timeout and zero drops. Stage 2 did not start. Roll Stage 3D's best success count was 125/128 with zero drops and 32.67° peak twist. The least peak twist was 30.2079° with 124/128 and zero drops, above the strict <30.0° gate.

The separate two-seed CPU diagnostic used the lowest-twist Roll checkpoint `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/checkpoints/000015728640`. Seed 13 solved all 20 moves. Seed 14 verified 7/17 before losing the settled top-face pose during TurnU on move 8. Both trials had zero drops and retries. Logs are in `logs/gate2_sprint6_roll_seed_diagnostic`. This diagnostic did not qualify the Roll checkpoint for promotion.

The observed 20-seed incumbent remains 11/20, with zero drops and retries. The four-policy matrix, full v6 gates, video, promotion, official production export, 50-seed SIL, final bring-up report, and local commits were gated on qualification. Validation and digest evidence for the four reference exports is in `logs/gate2_sprint6_reference_export/validation.json`.

## Resume evidence

```bash
cd /home/kelga/robotics
cat logs/AmazingHandCubeTurnU_NegReal-20261216-112745-turnU_neg_stage1_15m/sprint6_isolated.json logs/AmazingHandCubeRoll90ZeroCam-20261216-113735-roll_stage3d_120x_15m/sprint6_isolated.json
```
