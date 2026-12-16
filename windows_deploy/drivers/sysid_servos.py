"""Native Windows serial discovery and one-servo-at-a-time position measurement."""
import argparse
from pathlib import Path
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from serial.tools import list_ports
from drivers.hand_driver import DT, HandDriver, MockHandDriver
from project import ROOT, config, write_json


def characterize(hand):
    initial = hand.read_qpos().astype(float)
    if ((initial - .25 < hand.low) | (initial + .25 > hand.high)).any():
        raise ValueError("Place all joints within 0.25 rad of the configured travel limits' interior")
    hand.set_torque(True)
    rows = []
    for index, servo_id in enumerate(hand.ids):
        for step in (.25, -.25, 0):
            target = initial.copy()
            target[index] += step
            samples = []
            for _ in range(10):
                started = time.perf_counter()
                requested = hand.write_targets(target)
                actual = hand.read_qpos()
                done = time.perf_counter()
                samples.append((done, 1000 * (done - started), float(actual[index]), float(requested[index])))
                time.sleep(max(0, DT - (done - started)))
            time_s, latency, positions, requests = np.asarray(samples).T
            rows.append(dict(servo_id=servo_id, step_rad=step, mean_round_trip_ms=float(latency.mean()),
                             max_round_trip_ms=float(latency.max()),
                             peak_slew_rad_s=float(np.max(np.abs(np.diff(positions) / np.diff(time_s)))),
                             final_tracking_error_rad=float(abs(positions[-1] - target[index])),
                             mean_command_tracking_error_rad=float(np.mean(np.abs(positions - requests)))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--arm", action="store_true", help="Enable physical torque and apply the test steps")
    parser.add_argument("--output", type=Path, default=ROOT / "logs/sysid_report.json")
    args = parser.parse_args()
    if args.scan:
        for port in list_ports.comports():
            print(f"{port.device} {port.description}")
        return
    cfg = config()["servo"]
    hand = (MockHandDriver if args.mock else HandDriver)(cfg)
    try:
        hand.connect()
        if not (args.arm or args.mock):
            print(f"Verified position replies from IDs {hand.ids}")
            return
        rows = characterize(hand)
        write_json(args.output, {
            "mock": args.mock, "results": rows,
            "reference": {"control_step_ms": 50, "modeled_command_delay_steps": 1,
                          "configured_command_slew_rad_s": hand.slew,
                          "torque_friction_detent": "Outside the scope of this servo position test"},
            "round_trips_within_50_ms": sum(row["max_round_trip_ms"] <= 50 for row in rows),
        })
        print(f"{len(rows)} servo step measurements saved to {args.output}")
    finally:
        hand.close()


if __name__ == "__main__":
    main()
