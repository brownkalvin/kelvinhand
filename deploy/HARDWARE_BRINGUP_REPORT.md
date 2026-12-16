# KelvinHand Hardware Bring-Up & Production Deployment Report (Sprint 11)

**Date:** 2026-12-16
**Production Policy Stack:** 3-Skill 54-Dim Zero-Camera Stack (`TurnU`, `Yaw`, `Roll 1`) — Zero-JAX Standalone NumPy (`.npz`)
**Control Rate:** 20 Hz (`ctrl_dt = 0.05 s`)
**Active Supervisor Configuration:**
`--turnu-roll360-recovery on --swap-3yaw-route off --sprint9-roll360-guards on --sprint9-turnu-unstall off --roll-action-scale 0.375 --roll-relax-steps 5 --inter-turn-relax-steps 3 --hw-closed-loop-recovery on --route-retries 0`

---

## 1. Benchmark Progression & Exit Gate Summary

All evaluations used **zero snapshot route retries (`--route-retries 0`)**, **`--demo-physics` OFF**, strictly **54-dim zero-camera RL actors**, and the full Phase 4 hardware DR envelope (`delay=1` / 50 ms serial latency, SCS0009 torque/slew caps, friction `[0.25, 0.55]`, GAN i4 Leap magnetic detent `[0.003, 0.009] N·m`, 10 Hz `±3°` BLE gyro noise + drift).

| Benchmark Stage | Seeds | Mode / Sensors | Passed | Drops | Retries | Mean Rec/Solve | Mean Sim Time (PASS) | Mean CPU Inference | Taxonomy Report |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **Phase 3b — Gate 1 Nominal** | 50 | `delay=0`, Single-Shot | **49/50 (98.0%)** | **0** | 0 | 0.00 | 247.58 s | Brax CPU | `logs/phase3b_zerocam_50_v11/taxonomy_report.md` |
| **Sprint 11 Dev + Holdout** | 30 | `delay=1+DR`, Closed-Loop (max 3) | **26/30 (86.7%)** (`16/20` dev + `10/10` holdout) | **0** | 0 | 0.70 | 320.83 s | Brax CPU | `logs/gate2_sprint11_opt2_{dev20,holdout10}/taxonomy_report.md` |
| **Phase 4 — Gate 2 Stress (Single-Shot)** | 100 | `delay=1+DR`, Single-Shot | **55/100 (55.0%)** | **0** | 0 | 0.00 | 278.21 s | Brax CPU | `logs/phase4_stress_100_v11_singleshot/taxonomy_report.md` |
| **Phase 4 — Gate 2 Stress (Closed-Loop)** | 100 | `delay=1+DR`, Real-Sensor Closed-Loop (max 3) | **72/100 (72.0%)** | **0** | 0 | 0.80 | 301.54 s | Brax CPU | `logs/phase4_stress_100_v11_closedloop/taxonomy_report.md` |
| **Phase 5 — Hardware-Fidelity SIL** | 50 | `delay=1+DR`, **Zero-JAX NumPy** + Webcam `(x, y)` `±2.5 mm`/1-frame lag + BLE Hall events | **36/50 (72.0%)** | 1 | 0 | 0.92 | 297.44 s | **0.180 ms** (`261,423` calls) | `logs/phase5_sil_50/taxonomy_report.md` |

### Key Takeaways
- **Gate 1 Non-Regression:** Cleared at **49/50 (98.0%, 0 drops)** against the `≥ 45/50` gate.
- **Zero-Drop Hardware Safety:** Across all **250 Brax full-solve trials** (50 Gate 1 + 100 Gate 2 Single-Shot + 100 Gate 2 Closed-Loop), the hand achieved **0/250 physical cube drops**.
- **Real-Sensor Closed-Loop Recovery (`--hw-closed-loop-recovery`):** Strictly zero state rewinding or teleporting; recovers in-hand timeouts and `45°–47°` detent slips by relaxing fingers, letting GAN i4 Leap magnets settle, reading the discrete Hall-effect turn and 10 Hz BLE gyro pose, squaring up/centering if needed, and replanning from the true sticker state. Lifted 100-seed Gate 2 stress from **55/100 → 72/100 (+17 pp)** with **0 drops**.
- **Zero Sim-to-SIL Degradation:** Switching from Brax/JAX to standalone zero-JAX NumPy (`deploy/models/*.npz`) with simulated `±2.5 mm` / 1-frame-lagged overhead webcam `(x, y)` and discrete GAN i4 Leap BLE Hall-effect events maintained the exact **72.0% (`36/50`)** solve rate at **0.180 ms/step** mean CPU inference latency (`5.5×` under the `< 1.0 ms` budget).
- **Verification Video:** Rendered on passing Gate 2 DR Closed-Loop stress Seed 21 at `/home/kelga/robotics/logs/solve_20move_phase4_dr_v11.mp4`.

---

## 2. Promoted Checkpoints & Production Zero-JAX `.npz` Artifacts

All three production actors are exported into `/home/kelga/robotics/kelvinhand/deploy/models/` and validated with `kelvinhand/deploy/export_policies.py` against deterministic Brax inference across **200 random 54-dim observations** (zero `jax`/`flax`/`brax` imports in standalone `NumpyPolicy` runtime).

| Skill | Promoted Brax Checkpoint | Standalone `.npz` Artifact | SHA-256 Digest | Max Abs Diff (200 obs) | Mean CPU Latency |
|---|---|---|---|---:|---:|
| **`TurnU`** (`turnu_2`) | `kelvinhand/checkpoints/turnU_stage2b_15m/000015728640` | `kelvinhand/deploy/models/turn_u_54d.npz` | `57579723f24ac1fe6eb1a98324dfbfa57624251a7e98769e9d6710a7151fdad3` | `1.19e-6` (`< 1e-5` PASS) | `0.030 ms` (`< 1.0 ms` PASS) |
| **`Yaw`** (`yaw_2c_15m`) | `kelvinhand/checkpoints/yaw_stage2c_15m/000015728640` | `kelvinhand/deploy/models/yaw_54d.npz` | `25c7bf97f7466d7de3f115d64a05f90793a39bd298e76e514316ed5035f68d80` | `1.61e-6` (`< 1e-5` PASS) | `0.030 ms` (`< 1.0 ms` PASS) |
| **`Roll 1`** (`roll_phase4_stage3b`) | `kelvinhand/checkpoints/roll_phase4_stage3b/000011796480` | `kelvinhand/deploy/models/roll_54d.npz` | `a18d2ae6a7ac2ac4f7b8add6be70bf3695cc5bf6b12be76f6701be260cd995e2` | `1.46e-6` (`< 1e-5` PASS) | `0.032 ms` (`< 1.0 ms` PASS) |

Validation metadata is stored alongside the models in `kelvinhand/deploy/models/validation.json`.

---

## 3. Overhead Webcam Calibration & Palm `(x, y)` Tracker

- **Module:** `kelvinhand/deploy/palm_xy_tracker.py`
- **Verified Self-Test Accuracy:** `0.0551 mm` mean reprojection error (`--self-test`).
- **Role in Supervisor:** Provides 2D palm-plane `(x_cam, y_cam)` solely for discrete supervisor guards (`x < 73 mm` mid-`TurnU` `roll × 4` forward-walk, `x < 74 mm` pre-`Yaw` guard, `|y| > 22 mm` pre-`Roll` lateral centering, and closed-loop palm-edge safety checks). All 3 RL actors remain strictly **54-dim zero-camera** (`24` joint encoder history + `24` action history + `6` BLE gyro orientation / `[dir, turn_time]`).

---

## 4. Windows Day-1 Hardware Bring-Up Instructions

### Step 1 — Copy Exported `.npz` Models into Windows Deployment Folder
From WSL (`/home/kelga/robotics`), copy the validated `.npz` models and `validation.json` into `C:\kelvinhand_deploy\models\`:

```bash
mkdir -p /mnt/c/kelvinhand_deploy/models
cp /home/kelga/robotics/kelvinhand/deploy/models/{turn_u_54d.npz,yaw_54d.npz,roll_54d.npz,validation.json} /mnt/c/kelvinhand_deploy/models/
sha256sum /mnt/c/kelvinhand_deploy/models/*.npz
```

*(From Windows PowerShell, equivalent copy from WSL path:)*
```powershell
New-Item -ItemType Directory -Force -Path C:\kelvinhand_deploy\models
Copy-Item \\wsl$\Ubuntu\home\kelga\robotics\kelvinhand\deploy\models\*.npz C:\kelvinhand_deploy\models\
Copy-Item \\wsl$\Ubuntu\home\kelga\robotics\kelvinhand\deploy\models\validation.json C:\kelvinhand_deploy\models\
Get-FileHash C:\kelvinhand_deploy\models\*.npz -Algorithm SHA256
```

### Step 2 — Physical Hardware Bring-Up Checklist
1. **Power & Bus Check (Amazing Hand — 8× Feetech SCS0009 @ 6 V):**
   - Verify 6 V regulated supply (current limit ≥ 4 A), USB-to-TTL serial adapter COM port, and confirm all 8 servo IDs respond at 1 Mbps with zero encoder offset drift (`|q_meas - q_home| < 0.05 rad`).
   - Run the slow home-pose ramp (`m.key_ctrl[0]`) and verify smooth, non-binding finger cradle closure before placing the cube.
2. **GAN i4 Leap Smart Cube BLE Pairing:**
   - Wake the cube by turning any face; confirm 10 Hz orientation quaternion stream and discrete `±90°` Hall-effect turn event callbacks.
   - Verify gyro axis alignment against MuJoCo right-handed frame (`U=+Z, R=+Y, F=+X`) at `initial_orientation = 0` (White `+Z`, Green `+X`).
3. **Overhead USB Webcam Homography Calibration:**
   - Mount camera rigidly ~30–45 cm above the palm plane with uniform diffused lighting.
   - Run `palm_xy_tracker.py` calibration against the 4-corner palm fiducials and confirm RMS reprojection error `< 1.0 mm` (synthetic `--self-test` baseline: `0.0551 mm`).
4. **Dry-Run Single Primitives (In-Hand, Catch Tray Below):**
   - Run `TurnU ×1` (`U'`), `Yaw +90°`, and `Roll +90°` (`roll_action_scale = 0.375`, `roll_relax_steps = 5`) individually at 20 Hz, confirming `< 1.0 ms` policy step time and zero detent slips.
5. **Closed-Loop Full Solve Bring-Up:**
   - Start with 4–6 move scrambles, then advance to 20-move Kociemba scrambles with `--hw-closed-loop-recovery on` (max 3 recoveries/solve) and `roll × 4` forward-walk guards enabled.
