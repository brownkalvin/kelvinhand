"""Run the lightweight native Windows verification phases and save evidence."""
import json
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "deploy_prep_state.md"
PREFIX = r".\win_env\Scripts\python.exe"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
PHASES = [
    ("Native environment", "config/hardware_config.yaml, requirements.txt, install_kociemba.py, win_env"),
    ("NumPy policy", "policy/numpy_policy.py, tests/test_numpy_policy.py"),
    ("Servo driver and SysID", "drivers/hand_driver.py, drivers/sysid_servos.py, tests/test_hand_driver.py"),
    ("GAN BLE", "drivers/gan_i4_client.py, tests/test_gan_i4_client.py"),
    ("Webcam", "vision/calibrate_webcam.py, vision/palm_xy_tracker.py, tests/test_vision.py"),
    ("Supervisor", "project.py, run_real_solver.py, tests/test_supervisor.py, README_BRINGUP.md, verify_deploy.py"),
]
LOGS = ROOT / "logs"


def read_status():
    if STATE.exists():
        lines = STATE.read_text(encoding="utf-8-sig").splitlines()
        return [next((line.split(" | ")[2] for line in lines if line.startswith(f"| {i} ")),
                     "NOT_STARTED") for i in range(1, 7)]
    return ["NOT_STARTED"] * 6


def record(states, notes):
    data = ["# Native Windows deployment", "", "| Phase | Scope | Status | Files |",
            "|---|---|---|---|"]
    for phase, ((scope, files), status) in enumerate(zip(PHASES, states), 1):
        data.append(f"| {phase} | {scope} | {status} | {files} |")
    data.extend(["", "Resume native PowerShell from `C:\\kelvinhand_deploy`.", "",
                 f"Next command `{PREFIX} verify_deploy.py`." if any(state != "PASSED" for state in states) else
                 f"Next hardware command `{PREFIX} drivers/sysid_servos.py --scan`.",
                 "", "Physical hardware and the final Sprint 10 model files require Day-1 verification.", ""])
    for phase, value in sorted(notes.items()):
        data.extend([f"## Phase {phase}", "", value, ""])
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text("\n".join(data), encoding="utf-8")
    temporary.replace(STATE)


def execute(log, *args):
    path = LOGS / f"{log}.txt"
    result = subprocess.run([sys.executable, "-u", *args], cwd=ROOT, text=True,
                            encoding="utf-8", errors="replace", capture_output=True)
    output = result.stdout + result.stderr
    path.write_text(output, encoding="utf-8")
    print(output, end="", flush=True)
    if result.returncode:
        raise RuntimeError(f"{args} failed. See {path}")
    return output


def verify(phase):
    if phase == 1:
        import numpy, cv2, bleak, serial, kociemba, yaml
        if os.name != "nt" or sys.version_info[:2] not in ((3, 11), (3, 12)):
            raise RuntimeError("Native Windows Python 3.11 or 3.12 is required")
        versions = ", ".join(f"{p} {version(p)}" for p in
                             ("numpy", "opencv-python", "bleak", "pyserial", "kociemba", "pyyaml", "pytest"))
        message = f"Windows {platform.machine()}, Python {platform.python_version()}. Imports verified. {versions}."
        print(message, flush=True)
        return message + " Kociemba uses its upstream pure-Python implementation because MSVC is unavailable."
    if phase == 2:
        return execute("phase2_policy", "-m", "pytest", "-q", "-s", "tests/test_numpy_policy.py")
    if phase == 3:
        output = execute("phase3_hand", "-m", "pytest", "-q", "tests/test_hand_driver.py")
        output += execute("phase3_sysid", "drivers/sysid_servos.py", "--mock")
        values = json.loads((LOGS / "sysid_report.json").read_text())
        assert values["mock"] and len(values["results"]) == 24
        output += f"Maximum mock round trip {max(r['max_round_trip_ms'] for r in values['results']):.3f} ms."
        return output
    if phase == 4:
        return execute("phase4_gan", "-m", "pytest", "-q", "tests/test_gan_i4_client.py")
    if phase == 5:
        return (execute("phase5_camera", "vision/palm_xy_tracker.py", "--self-test")
                + execute("phase5_vision", "-m", "pytest", "-q", "tests/test_vision.py"))
    output = execute("phase6_mock", "run_real_solver.py", "--mock", "--dummy-weights", "--scramble", "R U R' U'")
    path, = (Path(line.strip()) for line in output.splitlines()
             if line.strip().endswith(".json") and Path(line.strip()).name.startswith("real_solve_"))
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["mock"] and row["status"] == "solved" and row["missed_deadlines"] == 0
    assert abs(row["mean_period_ms"] - 50) < 1 and row["mean_compute_ms"] < 5
    assert sum(move["roll360_recoveries"] for move in row["moves"]) >= 1
    assert any(move["confirmed_events"] for move in row["moves"])
    output += (f"Mean period {row['mean_period_ms']:.3f} ms, mean compute {row['mean_compute_ms']:.3f} ms, "
               f"p95 jitter {row['jitter_p95_ms']:.3f} ms, zero missed deadlines.\n")
    return output + execute("phase6_pytest", "-m", "pytest", "-v")


def main():
    states = read_status()
    note_path = LOGS / "phase_verification.json"
    notes = {} if not note_path.exists() else {int(i): value for i, value in json.loads(note_path.read_text()).items()}
    for index, status in enumerate(states):
        if status == "PASSED":
            continue
        phase = index + 1
        states[index] = "IN_PROGRESS"
        record(states, notes)
        try:
            notes[phase] = verify(phase).strip()
        except Exception as exc:
            notes[phase] = str(exc)
            states[index] = "FAILED"
            record(states, notes)
            raise
        states[index] = "PASSED"
        note_path.write_text(json.dumps(notes, indent=2), encoding="utf-8")
        record(states, notes)


if __name__ == "__main__":
    main()
