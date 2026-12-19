# Robotics Workspace Index

Updated: 2026-12-16
Workspace root: `/home/kelga/robotics`

## Directory Layout

| Path | Purpose |
| --- | --- |
| `/home/kelga/robotics/` | Active solver, SIL supervisor, evaluation, verification, and Gate 2 sprint scripts + top-level handoff docs. |
| `/home/kelga/robotics/videos/` | Organized solve and primitive MP4 recordings (`solves_phase4/`, `solves_complete/`, `solves_incomplete/`, `primitives/`). See `videos/INDEX.md` in the workspace. |
| `/home/kelga/robotics/logs/` | Active training/checkpoint directories (`AmazingHandCube*`, never moved), named Phase 2–4 & Gate 2 benchmark suites, Gate 2 state docs and winner/decision JSONs, and handoff-referenced audit logs. |
| `/home/kelga/robotics/logs/probes/` | Archived scratch probe directories (`phase4_*_<rand>`), diagnostic/solve `.log` & `.json` files, and `logs/probes/gate2/` (Gate 2 driver/probe/smoke logs, scratch JSONs, and smoke directories). |
| `/home/kelga/robotics/logs/training_logs/` | Loose `.log` files from historical and Gate 2 PPO training runs. |
| `/home/kelga/robotics/archive/` | Legacy scripts (`legacy_scripts/`), preview PNGs (`previews/`), and earlier rollback snapshots (`layer_turn_rollbacks/`, `reorient_baseline/`, `reseat/`). |
| `/home/kelga/robotics/kelvinhand/` | Project assets, locked winning checkpoints (`kelvinhand/checkpoints/`), deployment scaffolds (`kelvinhand/deploy/`), and custom configs (untouched). |
| `/home/kelga/robotics/mujoco_playground/` | MuJoCo Playground & AmazingHand RL task definitions and `train_jax_ppo.py` (untouched). |
| `/home/kelga/robotics/AmazingHand/` | Upstream AmazingHand CAD/URDF/assets repository (untouched). |
| `/home/kelga/robotics/rl_env/` | Python virtual environment with MuJoCo, JAX, Brax, Kociemba, mediapy (untouched). |

---

## Active Top-Level Scripts & Docs

### Core Solver, Evaluation & Verification Scripts
- `solve_sim.py` — Main Rubik's Cube supervisor, Kociemba planner, MuJoCo rollout engine, and EGL video renderer.
- `solve_sim_sil.py` — Standalone software-in-the-loop (SIL) supervisor using NumPy-exported policies (no JAX/Brax/Flax).
- `audit_benchmark.py` — Audits benchmark run outputs and verifies compliance/metrics.
- `evaluate_phase4.py` — Phase 4 evaluation harness (physics DR, action delay, gyro noise).
- `build_roll_spawn_table.py` — Generates roll/TurnU spawn state tables for training/evaluation.
- `verify_initial_hold.py` — Verifies initial cube hold stability before reorientation/turning.
- `verify_phase4_roll.py` — Verifies Phase 4 roll primitive behavior and settlement.
- `verify_gate2_turnu.py` — Verifies Gate 2 TurnU checkpoints under delayed Warp and CPU probes.
- `verify_gate2_sprint2_yaw.py` — Verifies Gate 2 Yaw checkpoints under delayed Warp and CPU probes.
- `eval_roll90_zerocam.py` — Evaluates `AmazingHandCubeRoll90ZeroCam` checkpoints.
- `run_realistic_50.py` — Runs 50-seed realistic fixed-physics benchmark suite.
- `train_roll90_zerocam_dagger.py` — DAgger training script for zero-camera roll90 policy.

### Gate 2 Benchmark & Sprint Runners
- `run_gate2_benchmark.py` — Shared Gate 2 benchmark, primitive stress, and matrix evaluation harness.
- `run_gate2_final_evals.sh` — Final exit-gate evaluation wrapper for a 3-checkpoint stack.
- `run_gate2_marathon.py` — Gate 2 Sprint 3 matrix runner and shared state-file helpers (`write`, `TURN`, `rank`).
- `run_gate2_marathon_recovery.py` — Gate 2 marathon recovery cycles (2A/2B/2C) and shared GPU runner helpers.
- `run_gate2_marathon_yaw_eval.py` — Stage 2D delayed-Warp and 75 mm CPU yaw evaluator invoked by marathon recovery.
- `run_gate2_sprint4.py` — Gate 2 Sprint 4 Phase 1 (Roll 3C comparison & seat guard) runner.
- `gate2_sprint4_training.py` — Gate 2 Sprint 4 Phase 2 (TurnU Stage 2D) training & evaluation runner.
- `gate2_sprint4_yaw_neg.py` — Gate 2 Sprint 4 Phase 3 (Negative Yaw) training & evaluation runner.
- `run_gate2_sprint5.py` — Gate 2 Sprint 5 supervisor upgrade & ablation runner (`phase1`, `reseat`, `route`).

### Documentation
- [Workspace index](WORKSPACE_INDEX.md) — This workspace map.
- [Project handoff](AMAZINGHAND_HANDOFF.md) — Solver architecture and reproduction commands.
- [Full-solve report](../reports/AMAZINGHAND_FULL_SOLVE_REPORT.md) — Full-solve integration.
- `videos/INDEX.md` — Full catalog of organized videos.

---

## Named Benchmark Directories & Key Logs (`logs/`)

### Gate 2 State Docs, Decisions & Benchmark Suites
| Path | Description |
| --- | --- |
| `logs/gate2_sprint5_state.md` | Latest Gate 2 Sprint 5 state log (supervisor upgrades and ablations). |
| `logs/gate2_sprint4_state.md` | Gate 2 Sprint 4 state log (Roll 3C, TurnU 2D, Negative Yaw, SIL/export scaffolds). |
| `logs/gate2_marathon_state.md` | Gate 2 Sprint 3 / marathon recovery state log. |
| `logs/gate2_sprint2_state.md` | Gate 2 Sprint 2 triage and Yaw Stage 2C state log. |
| `logs/gate2_overnight_state.md` | Initial Phase 4 Gate 2 overnight recovery state log. |
| `logs/gate2_marathon_winner.json` | Recorded incumbent checkpoint trio (11/20, 0 drops, 0 retries) read by Sprint 4/5 runners. |
| `logs/gate2_sprint4_phase{1,2}_decision.json` | Sprint 4 Phase 1 & Phase 2 decision records read by Sprint 4 training/yaw scripts. |
| `logs/gate2_sprint5_{phase1,reseat,route}/` | Sprint 5 supervisor upgrade and flag ablation 20-seed stress panels. |
| `logs/gate2_sprint4_{phase1,phase1_seatguard,phase2,phase3}/` | Sprint 4 evaluation panels and training logs. |
| `logs/gate2_sprint4_export{,_yaw_neg}_reference/` | Reference NumPy-exported policy `.npz` bundles for SIL validation. |
| `logs/gate2_sprint3_matrix_20/` | Sprint 3 20-seed composed matrix (contains incumbent winner taxonomy). |
| `logs/gate2_marathon_cycle2{a,b,c}/` | Marathon recovery cycle evaluations. |
| `logs/gate2_matrix_20{,_relax_4,_relax_5}/` | Overnight 20-seed composed matrix and relax-step sweeps. |
| `logs/gate2_cpu_primitive/` & `logs/gate2_sprint2_triage/` | Gate 2 CPU primitive stress and Sprint 2 triage outputs. |

### Phase 2–4 Benchmark Suites & Audit Logs
| Path | Description |
| --- | --- |
| `logs/phase4_stress_100_v2/` | Latest 100-seed Phase 4 DR stress benchmark. |
| `logs/phase4_stress_100/` | Initial 100-seed Phase 4 DR stress benchmark. |
| `logs/phase3b_zerocam_50_v2/` | Latest 50-seed Phase 3b zero-camera benchmark. |
| `logs/phase3b_zerocam_50/` | Initial 50-seed Phase 3b zero-camera benchmark. |
| `logs/phase3_zerocam_50/` | Phase 3 zero-camera 50-seed benchmark. |
| `logs/phase2_realistic_50_tuned/` | Phase 2 realistic 50-seed benchmark (tuned). |
| `logs/phase2_realistic_50/` | Phase 2 realistic 50-seed benchmark. |
| `logs/overnight_run/` | Overnight training/eval batch outputs. |
| `logs/phase4_delay_audit_JUNvWr.log` | Handoff-referenced Phase 4 action-delay audit log. |
| `logs/phase4_regression_FF8Lmk.log` | Handoff-referenced Phase 4 regression check log. |

---

## Locked & Winning Checkpoints

### Gate 2 Current Incumbent Stack (11/20 Stress, 0 Drops, 0 Retries)
- **Turn U (Stage 2b):** `logs/AmazingHandCubeTurnUReal-20261215-225200-turnU_stage2b_15m/checkpoints/000015728640`
- **Yaw (Stage 2c):** `logs/AmazingHandCubeFlipYawReal-20261216-012306-yaw_stage2c_15m/checkpoints/000015728640`
- **Roll 90° Zero-Cam (Phase 4 Stage 3b):** `kelvinhand/checkpoints/roll_phase4_stage3b/000011796480`

### Phase 4 Active Winning Stack
- **Yaw (Phase 4 Stage 2b):**
  - Run checkpoint: `logs/AmazingHandCubeFlipYawReal-20261215-212546-yaw_stage2b_15m/checkpoints/000015728640`
  - Locked copy: `kelvinhand/checkpoints/yaw_phase4_stage2b/`
- **Roll 90° Zero-Cam (Phase 4 Stage 3b):**
  - Run checkpoint: `logs/AmazingHandCubeRoll90ZeroCam-20261215-210019-roll_stage3b_15m/checkpoints/000011796480`
  - Locked copy: `kelvinhand/checkpoints/roll_phase4_stage3b/`
- **Turn U (Phase 4 Capture):**
  - Locked copy: `kelvinhand/checkpoints/turnU_phase4_capture/000003932160`

### Earlier Locked / Baseline Checkpoints (`kelvinhand/checkpoints/`)
- `reorient_dr_600m/000602931200` — Original 600M DR reorientation checkpoint (warm-start source).
- `reorient_500m/` & `reorient_200m/` — Earlier reorientation milestones.
- `turnU_dr_292m/000291962880` — Earlier 292M DR TurnU winner.
- `roll90Real_palmseat_13m/` — Phase 2 realistic roll90 palmseat checkpoint.
- `roll90ZeroCam_turnseat_7m/` — Phase 3 zero-camera roll90 turnseat checkpoint.
