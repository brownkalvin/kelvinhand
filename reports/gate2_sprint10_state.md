# Gate 2 Sprint 10

| Phase | Status |
|---|---|
| 0 · Failure-trace audit | PASSED |
| 1 · Zero-training tuning & guard closure | PASSED |
| 2 · Clean njmax=512 + matched-scale Roll polish | PASSED |
| 3 · Secondary polish & 10-seed holdout | FAILED |
| 4 · Full exit gates, video & promotion | NOT_STARTED |
| 5 · Production NumPy export | NOT_STARTED |
| 6 · Official 50-seed SIL benchmark | NOT_STARTED |
| 7 · Webcam noise & latency sensitivity sweep | NOT_STARTED |
| 8 · Bring-up report & repository archival | NOT_STARTED |

## Resume Command

```bash
cd /home/kelga/robotics
./rl_env/bin/python -u run_gate2_sprint10.py phase1 2>&1 | tee logs/gate2_sprint10_phase1_driver.log
```

## Starting Sprint 9 `14/20` Stack (0 Drops, 0 Retries)
- **TurnU (`turnu_2`):** `/home/kelga/robotics/logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- **Yaw (`yaw_2c_15m`):** `/home/kelga/robotics/logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- **Roll 1 (`roll_phase4_stage3b`):** `/home/kelga/robotics/kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`
- **Base Flags:** `--turnu-roll360-recovery on --swap-3yaw-route off --sprint9-roll360-guards on --sprint9-turnu-unstall off`

## Phase 0 — Failure-Trace Audit (`logs/gate2_sprint9_1a_roll360_guards/`)
1. **Seed 6 (`Move 4 U`, `yaw yaw yaw roll`):** Entered Roll at `rel_mm=[-0.3, -6.5, -16.7]` (`|y| = 6.5 mm`, below Sprint 9's `22 mm` pre-Roll guard), then drifted *during* Roll to `y = -40.3 mm` (`closest error = 72.8 deg`, upright, `hinge = -2.4 deg`). Targeted by mid-Roll lateral `roll × 4` rescue (`step >= 30`, `|y| > 30 mm`, `R22 >= 0.85`).
2. **Seed 19 (`Move 5 F'`, `yaw yaw yaw roll`):** `Mid-Yaw rollx4 rescue` fired at `x = 67.9 mm`; pre-Roll open relax shifted to `x = 66.2 mm` (`rel_mm=[-28.8, 4.1, -16.4]`) and Roll #1 timed out (`closest error = 107.6 deg`).
3. **Seed 12 (`Move 8 L`, `yaw yaw yaw roll`):** `Mid-Yaw rollx4 rescue` succeeded from `59.6 mm`; then `Pre-Yaw rollx4 guard` fired at `x = 72.5 mm`, relaxed to `x = 68.6 mm` (`rel_mm=[-26.4, 2.3, -16.7]`), and Roll #1 slipped `46.2 deg` (`+1.2 deg` past 45° saddle), joining Seed 14 (`45.9 deg`) and Seed 15 (`45.3 deg`). Targeted by downward `--roll-action-scale` sweep (`0.35`, `0.33`, `0.31`).
4. **Seed 1 (`Move 14 U2`, `yaw yaw roll`):** Stalled at `ang = 45.5 deg` (`x = 83.3 mm`). Sprint 9's 45-step `TurnU` unstall fired on Seed 1 at `45.3 deg` (still timed out) and falsely triggered on Seed 13 (`PASS -> FAIL`). Targeted by 90-step high-threshold `--sprint10-turnu-unstall`.

## Phase 1 — Zero-Training Tuning & Guard Closure

| Step | Passed | Drops | Retries | Kept? | Taxonomy |
|---|---:|---:|---:|---|---|
| Sprint 9 Baseline (`0.375`) | 14/20 | 0 | 0 | Baseline | `/home/kelga/robotics/logs/gate2_sprint9_1a_roll360_guards/taxonomy_report.md` |
| 1A (scale=0.35) | 11/20 | 0 | 0 | False | `/home/kelga/robotics/logs/gate2_sprint10_1a_scale035/taxonomy_report.md` |
| 1A (scale=0.33) | 9/20 | 0 | 0 | False | `/home/kelga/robotics/logs/gate2_sprint10_1a_scale033/taxonomy_report.md` |
| 1A (scale=0.31) | 10/20 | 0 | 0 | False | `/home/kelga/robotics/logs/gate2_sprint10_1a_scale031/taxonomy_report.md` |
| 1A (scale=0.29) | 9/20 | 0 | 0 | False | `/home/kelga/robotics/logs/gate2_sprint10_1a_scale029/taxonomy_report.md` |
| 1B (roll-entry-guards) | 14/20 | 1 | 0 | False | `/home/kelga/robotics/logs/gate2_sprint10_1b_roll_guards/taxonomy_report.md` |
| 1C (turnu-unstall-90) | 14/20 | 0 | 0 | False | `/home/kelga/robotics/logs/gate2_sprint10_1c_turnu_unstall/taxonomy_report.md` |

**Phase 1 Winning Stack (14/20, 0 drops, 0 retries):**
- Flags: `--turnu-roll360-recovery on --swap-3yaw-route off --sprint9-roll360-guards on --sprint9-turnu-unstall off --sprint10-roll-entry-guards off --sprint10-turnu-unstall off`
- Taxonomy: `/home/kelga/robotics/logs/gate2_sprint9_1a_roll360_guards/taxonomy_report.md`

# Phase 4 hardware fidelity

## Summary Metrics
- **Total Seeds**: 20
- **PASS / FAIL**: 14 PASS / 6 FAIL (70.0%)
- **Exit Gate (>= 17/20)**: FAIL
- **Cube Drop Events**: 0 (seeds: None)
- **Route Retries**: 0
- **Sim Time (PASS)**: mean=289.85s | median=279.05s | min=240.80s | max=354.75s
- **Kociemba Moves (PASS)**: mean=20.6 | min=19 | max=21
- **Peak Layer Twist (PASS)**: mean=29.3 deg | max=36.8 deg
- **Peak Layer Twist (ALL)**: mean=31.4 deg | max=46.2 deg

## Failure Taxonomy
| Failure Category | Count | Share of Fails | Seeds |
|---|---:|---:|---|
| Detent slip (>= 45 deg or wrong detent) | 3 | 50.0% | 12, 14, 15 |
| TurnU execution timeout | 1 | 16.7% | 1 |
| Roll execution timeout | 1 | 16.7% | 6 |
| Roll timeout / off-seat landing (x < 82 mm) | 1 | 16.7% | 19 |

## Per-Seed Failure Details
| Seed | Moves Verified | Move Failed | Route | Category | Peak Twist | Position / Detail |
|---:|---:|---|---|---|---:|---|
| 1 | 13/21 | Move 14 U2 | `yaw yaw roll` | TurnU execution timeout | 25.7 deg | cube=[0.0833, -0.004, 0.0286] — [Move 14 U2] TURN U TIMEOUT at turn 1/2 (ang=45.5 deg, cube=[0.0833, -0.004, 0.0286], palm=[0.095, 0.0, 0.045]) |
| 6 | 3/22 | Move 4 U | `yaw yaw yaw roll` | Roll execution timeout | 23.7 deg | cube=[0.1072, -0.0403, 0.0271] — [Move 4 U] ROLL TIMEOUT (closest error=72.8 deg, peak layer twist=15.0 deg, cube=[0.1072, -0.0403, 0.0271] m, hinge=-2.4 deg) |
| 12 | 7/21 | Move 8 L | `yaw yaw yaw roll` | Detent slip (>= 45 deg or wrong detent) | 46.2 deg | last_rel_mm=[-26.4, 2.3, -16.7] — [Move 8 L] Layer left its detent during roll: 46.2 deg |
| 14 | 4/17 | Move 5 L2 | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.9 deg | last_rel_mm=[-18.1, 3.2, -16.4] — [Move 5 L2] Layer left its detent during roll: 45.9 deg |
| 15 | 2/20 | Move 3 D | `roll` | Detent slip (>= 45 deg or wrong detent) | 45.3 deg | last_rel_mm=[-3.2, -3.6, -16.5] — [Move 3 D] Layer left its detent during roll: 45.3 deg |
| 19 | 4/22 | Move 5 F' | `yaw yaw yaw roll` | Roll timeout / off-seat landing (x < 82 mm) | 30.1 deg | cube=[0.0662, 0.0147, 0.0286] — [Move 5 F'] ROLL TIMEOUT (closest error=107.6 deg, peak layer twist=19.5 deg, cube=[0.0662, 0.0147, 0.0286] m, hinge=+0.0 deg) |

Capturing expanded 50/50 composed Roll handoff bank (`seeds 101-140`) and training `roll_stage3g_clean512_15m` (`njmax=512`, matched `action_scale`).
- Resume: `cd /home/kelga/robotics && ./rl_env/bin/python -u run_gate2_sprint10.py phase2 2>&1 | tee logs/gate2_sprint10_phase2_driver.log`

## Phase 2 — Clean `njmax=512` + Matched-Scale Roll Polish (`roll_stage3g_clean512_15m`)

- Mixed bank `/home/kelga/robotics/logs/gate2_sprint10_phase2/composed_roll_reset_bank_400.npz` counts: `{'bank': 524, 'turn': 168, 'yaw': 356}`
- Matched `action_scale`: `0.375`, `njmax=512`, `overflow/njmax` log mentions: `5`
- Run dir: `/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-20261216-213537-roll_stage3g_clean512_15m`

| Checkpoint | Delayed Warp | Drops | Peak Twist | Iso Gate (>=124, <29 deg) |
|---|---:|---:|---:|---|
| `000005242880` | 125/128 | 0 | 34.23° | False |
| `000010485760` | 126/128 | 0 | 29.88° | False |
| `000015728640` | 126/128 | 0 | 28.46° | True |

| Composed Panel | Passed | Drops | Retries | Taxonomy |
|---|---:|---:|---:|---|
| `000015728640` | 10/20 | 0 | 0 | `/home/kelga/robotics/logs/gate2_sprint10_phase2/000015728640/taxonomy_report.md` |
| `000010485760` | 8/20 | 1 | 0 | `/home/kelga/robotics/logs/gate2_sprint10_phase2/000010485760/taxonomy_report.md` |

**Selected after Phase 2:** 14/20, 0 drops, 0 retries (kept new Roll: `False`).
- Winning taxonomy: `/home/kelga/robotics/logs/gate2_sprint9_1a_roll360_guards/taxonomy_report.md`

## Step 3B — 10-Seed Unseen Holdout (`Seeds 21–30`)

- Holdout (`Seeds 21–30`): **6/10**, 0 drops, 0 retries (`/home/kelga/robotics/logs/gate2_sprint10_holdout_10/taxonomy_report.md`)
- Combined (`Seeds 1–30`): **20/30**, 0 drops, 0 retries (FAIL <24/30)

## Sprint 10 Exit Summary

- **Step 3A (Secondary Polish):** `SKIPPED` — the selected `14/20` stack had only 1 TurnU timeout and 0 Yaw failures (neither reached ≥ 2 failures).
- **Step 3B (Unseen 10-Seed Holdout, `Seeds 21–30`):** **6/10 (60.0%), 0 drops, 0 retries** (`logs/gate2_sprint10_holdout_10/taxonomy_report.md`). All 4 holdout failures were Roll (`Seed 25`: `45.0°` detent slip, `Seed 26`: `47.1°` detent slip, `Seed 24`: rear-palm Roll timeout at `x = 60.8 mm`, `Seed 30`: Roll timeout at `y = -16.8 mm`; 0 TurnU failures, 0 Yaw failures).
- **Combined 30-Seed Stress (`Seeds 1–30`):** **20/30 (66.7%), 0 drops, 0 retries** (`14/20` on `Seeds 1–20` + `6/10` on unseen `Seeds 21–30`) — consistent zero-drop generalization, below the Phase 3 exit gate (`≥ 24/30` and `Seeds 1–20 ≥ 16/20`).
- **Phase 2 Warp Cleanliness Note:** `training_overflow_mentions: 5` in `logs/gate2_sprint10/phase2.json` matched only config lines (`njmax: 512`) and cached Warp kernel names (`_efc_nnz_overflow`, `_check_overflow_builder`) — **0 actual constraint-buffer overflow warnings** occurred at `njmax=512`.
- **Phases 4–8:** Remain `NOT_STARTED` per the Phase 3 `< 23/30` / `< 16/20` stop gate. No checkpoints were promoted, no production `.npz` export or official SIL run was executed, and no `git commit` was created.
