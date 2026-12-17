"""Run or dry-run the KelvinHand 20 Hz deployment control loop."""
import argparse
from collections import deque
from contextlib import ExitStack
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import time

import kociemba
from kociemba.pykociemba.cubiecube import CubieCube, moveCube
from kociemba.pykociemba.facecube import FaceCube
import numpy as np

from drivers.gan_i4_client import (GanI4Client, MockGanI4Client, axis_angle, multiply, inverse, IDENTITY)
from drivers.hand_driver import DT, HandDriver, MockHandDriver
from policy.numpy_policy import NumpyPolicy, ROLES, write_dummy
from project import ROOT, config, write_json
from vision.palm_xy_tracker import MockPalmXYTracker, PalmXYTracker

FACE_ORDER = "URFDLB"
NORMALS = dict(zip(FACE_ORDER, ((0,0,1), (0,1,0), (1,0,0), (0,0,-1), (0,-1,0), (-1,0,0))))
ROTATIONS = {"yaw": np.array([[0,-1,0],[1,0,0],[0,0,1]]),
             "roll": np.array([[1,0,0],[0,0,-1],[0,1,0]])}
QUARTERS = {"yaw": axis_angle([0,0,1], 90), "roll": axis_angle([1,0,0], 90)}
SOLVED = "".join(face * 9 for face in FACE_ORDER)


def plan_reorientation(normal):
    """Shortest sequence of positive quarter rotations placing a face on top."""
    queue = deque([(tuple(normal), ())])
    visited = {tuple(normal)}
    while queue:
        side, route = queue.popleft()
        if side == NORMALS["U"]:
            return route
        for role, matrix in ROTATIONS.items():
            candidate = tuple(matrix @ side)
            if candidate not in visited:
                visited.add(candidate)
                queue.append((candidate, (*route, role)))
    raise ValueError("Invalid cube face normal")


def apply_move(cube, move):
    if len(move) not in (1, 2) or move[0] not in FACE_ORDER or move[1:] not in ("", "2", "'"):
        raise ValueError(f"Invalid move {move!r}")
    repeats = {"": 1, "2": 2, "'": 3}[move[1:]]
    for _ in range(repeats):
        cube.multiply(moveCube[FACE_ORDER.index(move[0])])


def cube_string(cube):
    return cube.toFaceCube().to_String()


def load_policies(model_dir):
    manifest = json.loads((model_dir / "validation.json").read_text(encoding="utf-8"))
    policies, hashes = {}, {}
    for role in ROLES:
        path = model_dir / f"{role}_54d.npz"
        hashes[role] = sha256(path.read_bytes()).hexdigest()
        if hashes[role] != manifest[role]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")
        policies[role] = NumpyPolicy(path)
    return policies, hashes


def policy_observation(role, qhist, ahist, gyro, settled_orientation, step):
    # Remove the already-accounted-for whole-cube rotation as the SIL solver does.
    pose = multiply(gyro, inverse(settled_orientation))
    if role == "turn_u":
        if pose[0] < 0:
            pose = -pose
        features = np.r_[pose, 1., min(step / 100., 1.)]
    else:
        w, x, y, z = multiply(pose, inverse(QUARTERS[role]))
        # Last two rows of the goal-relative rotation matrix, in row order.
        features = (2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                    2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y))
    return np.asarray(np.r_[qhist, ahist, features], dtype=np.float32)


class Supervisor:
    def __init__(self, settings, policies, hand, gan, camera, telemetry, mock=False):
        self.cfg, self.policies, self.hand = settings, policies, hand
        self.gan, self.camera, self.data, self.mock = gan, camera, telemetry, mock
        self.orientation = np.eye(3, dtype=int)
        self.quat_target = IDENTITY.copy()
        self.last_start = None
        self.deadline = None
        self.qhist = None
        self.ahist = None
        self.target = None
        self.move_telemetry = None
        self.max_recoveries = settings["supervisor"].get("max_recoveries", 3)
        if type(self.max_recoveries) is not int or self.max_recoveries < 0:
            raise ValueError("max_recoveries must be a nonnegative integer")
        self.data.update(max_recoveries=self.max_recoveries, recoveries_used=0,
                         policy_calls=dict.fromkeys(ROLES, 0))
        self.scales = {role: float(settings["supervisor"][f"{role.split('_')[0]}_action_scale"]) for role in ROLES}
        if any(not 0 < scale <= .5 for scale in self.scales.values()):
            raise ValueError("Invalid policy action scale")

    def sensors(self):
        quat, stamp = self.gan.get_quat()
        x, y, valid, captured = self.camera.get_xy()
        now = time.monotonic()
        if not stamp or now - stamp > self.cfg["gan"]["max_age_s"]:
            raise TimeoutError("GAN gyro is stale")
        if not valid or not np.isfinite([x, y]).all() or now - captured > self.cfg["camera"]["max_age_s"]:
            raise TimeoutError("Webcam seat estimate is missing or stale")
        return quat, stamp, (x, y)

    def arm(self):
        until = time.monotonic() + 12
        while True:
            try:
                self.sensors()
                break
            except TimeoutError:
                if time.monotonic() >= until or self.hand.tripped:
                    raise
                time.sleep(.05)
        if self.gan.pop_move_events():
            raise RuntimeError("Cube moved while waiting to arm")
        self.gan.rezero_gyro(IDENTITY)
        self.target = self.hand.read_qpos()
        self.hand.set_torque(True)
        self.deadline = time.perf_counter()

    def start_skill(self):
        self.qhist = None
        self.ahist = np.zeros(24, np.float32)

    def tick(self, role, step, hold=False):
        remaining = self.deadline - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        began = time.perf_counter()
        self.deadline += DT
        if self.last_start is not None:
            self.data["period_ms"].append(1000 * (began - self.last_start))
        self.last_start = began
        quat, stamp, xy = self.sensors()
        events = self.gan.pop_move_events()
        qpos = self.hand.read_qpos()
        self.qhist = np.tile(qpos, 3) if self.qhist is None else np.r_[qpos, self.qhist[:16]]
        if hold or events:
            action = np.zeros(8, np.float32)
        else:
            obs = policy_observation(role, self.qhist, self.ahist, quat, self.quat_target, step)
            action = self.policies[role].act(obs)
            self.data["policy_calls"][role] += 1
        self.ahist = np.r_[action, self.ahist[:16]]
        self.target = self.hand.write_targets(self.target + action * self.scales[role])
        elapsed = 1000 * (time.perf_counter() - began)
        self.data["compute_ms"].append(elapsed)
        self.move_telemetry["ticks"] += 1
        self.move_telemetry["last_seat_mm"] = list(xy)
        if time.perf_counter() >= self.deadline:
            self.data["missed_deadlines"] += 1
            raise TimeoutError("Control tick exceeded its 50 ms deadline")
        return quat, stamp, events

    def reorient(self, role):
        measured_goal = multiply(QUARTERS[role], self.quat_target)
        self.start_skill()
        previous_stamp = None
        settled = 0
        for step in range(260):
            if self.mock and step == 3:
                self.gan.emit(quaternion=measured_goal)
            quat, stamp, events = self.tick(role, step, hold=settled > 0)
            if events:
                raise RuntimeError(f"Unexpected layer motion during {role}: {events}")
            if stamp != previous_stamp:
                previous_stamp = stamp
                within = abs(np.dot(quat, measured_goal)) >= np.cos(np.deg2rad(20) / 2)
                settled = settled + 1 if within else 0
            if settled == 2:
                self.quat_target = measured_goal
                self.orientation = ROTATIONS[role] @ self.orientation
                return
        raise TimeoutError(f"{role} failed to reach the requested gyro orientation")

    def guard(self):
        _, _, (x, y) = self.sensors()
        cfg = self.cfg["supervisor"]
        if x >= cfg["roll360_min_x_mm"] and abs(y) <= cfg["lateral_max_y_mm"]:
            return
        if self.move_telemetry["roll360_recoveries"]:
            raise RuntimeError("Cube left the safe seat again within the same move")
        if self.data["recoveries_used"] >= self.max_recoveries:
            raise RuntimeError("Solve-wide recovery budget exhausted")
        self.data["recoveries_used"] += 1
        before = self.orientation.copy()
        for _ in range(4):
            self.reorient("roll")
        if not np.array_equal(before, self.orientation):
            raise RuntimeError("Four-Roll recovery changed symbolic orientation")
        if self.mock:
            self.camera.center()
        self.move_telemetry["roll360_recoveries"] += 1
        _, _, (x, y) = self.sensors()
        if x < cfg["roll360_min_x_mm"] or abs(y) > cfg["lateral_max_y_mm"]:
            raise RuntimeError("Four-Roll recovery did not restore the camera seat")

    def turn(self, expected):
        self.start_skill()
        for step in range(200):
            if self.mock and step == 3:
                self.gan.emit(move=expected)
            _, _, events = self.tick("turn_u", step)
            if not events:
                continue
            if events != [expected]:
                raise RuntimeError(f"Expected GAN {expected}, received {events}")
            for delay_step in range(6):
                _, _, extra = self.tick("turn_u", step + delay_step + 1, hold=True)
                if extra:
                    raise RuntimeError(f"Extra GAN turn during settle: {extra}")
            self.move_telemetry["confirmed_events"].append(expected)
            return
        raise TimeoutError(f"GAN never confirmed {expected}")

    def solve(self, initial, plan):
        direction = self.cfg["supervisor"]["turn_event_direction"]
        if direction not in ("cw", "ccw"):
            raise ValueError("turn_event_direction must be cw or ccw")
        self.data["initial_facelets"] = initial
        self.data["plan"] = plan
        cube = FaceCube(initial).toCubieCube()
        self.arm()
        for move in plan:
            telemetry = dict(move=move, ticks=0, roll360_recoveries=0, confirmed_events=[])
            self.data["moves"].append(telemetry)
            self.move_telemetry = telemetry
            started = time.perf_counter()
            self.guard()
            route = plan_reorientation(self.orientation @ NORMALS[move[0]])
            telemetry["route"] = list(route)
            for role in route:
                self.reorient(role)
                self.guard()
            clockwise = {"": 1, "2": 2, "'": 3}[move[1:]]
            event = move[0] + ("'" if direction == "ccw" else "")
            for _ in range((4 - clockwise) if direction == "ccw" else clockwise):
                self.turn(event)
                apply_move(cube, event)
            telemetry["elapsed_s"] = time.perf_counter() - started
        self.data["final_facelets"] = cube_string(cube)
        if self.data["final_facelets"] != SOLVED:
            raise RuntimeError("Confirmed move sequence did not solve the cube")


def initial_facelets(args, gan):
    seeded = None
    if args.scramble is not None:
        cube = CubieCube()
        for move in args.scramble.split():
            apply_move(cube, move)
        seeded = cube_string(cube)
    if args.mock:
        return seeded or SOLVED
    until = time.monotonic() + 12
    while gan.snapshot_facelets() is None:
        gan.get_quat()
        if time.monotonic() >= until:
            raise TimeoutError("No initial GAN facelet state")
        time.sleep(.05)
    scanned = gan.snapshot_facelets()
    if seeded and scanned != seeded:
        raise ValueError("GAN facelets differ from the requested scramble")
    return scanned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--arm", action="store_true", help="Enable physical torque")
    parser.add_argument("--scramble")
    parser.add_argument("--config", type=Path, default=ROOT / "config/hardware_config.yaml")
    parser.add_argument("--models", type=Path,
                        help="Validated model directory. Defaults to models for --arm.")
    parser.add_argument("--dummy-weights", action="store_true",
                        help="Generate placeholder policies for a mock-only test.")
    args = parser.parse_args()
    if not (args.arm ^ args.mock):
        parser.error("Select --mock or --arm")
    if args.dummy_weights and (not args.mock or args.models is not None):
        parser.error("--dummy-weights requires --mock and cannot be combined with --models")
    settings = config(args.config)
    model_dir = (args.models or (ROOT / "models")).resolve()
    if args.dummy_weights:
        model_dir = ROOT / "logs/mock_models"
        model_dir.mkdir(exist_ok=True)
        for seed, role in enumerate(ROLES):
            write_dummy(model_dir / f"{role}_54d.npz", seed)
        models = {role: NumpyPolicy(model_dir / f"{role}_54d.npz") for role in ROLES}
        hashes = {}
    else:
        models, hashes = load_policies(model_dir)
    telemetry = dict(mock=args.mock, target_hz=20, status="failed", moves=[], period_ms=[],
                     compute_ms=[], missed_deadlines=0, dummy_weights=args.dummy_weights,
                     model_dir=str(model_dir), model_sha256=hashes)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / "logs" / f"real_solve_{stamp}.json"
    try:
        with ExitStack() as stack:
            gan = (MockGanI4Client if args.mock else GanI4Client)(settings["gan"]).start()
            stack.callback(gan.close)
            if args.mock:
                camera = MockPalmXYTracker().start()
            else:
                camera = PalmXYTracker(np.load(ROOT / settings["camera"]["homography"], allow_pickle=False),
                                       settings["camera"]).start()
            stack.callback(camera.close)
            initial = initial_facelets(args, gan)
            plan = [] if initial == SOLVED else kociemba.solve(initial).split()
            if plan:
                hand = (MockHandDriver if args.mock else HandDriver)(settings["servo"])
                stack.callback(hand.close)
                hand.connect()
                Supervisor(settings, models, hand, gan, camera, telemetry, args.mock).solve(initial, plan)
                hand.set_torque(False)
                if not args.mock:
                    requested = time.monotonic()
                    gan.request_facelets()
                    while time.monotonic() - requested < 2:
                        observed, observed_stamp = gan.facelet_sample()
                        if observed_stamp >= requested and observed == SOLVED:
                            telemetry["verified_gan_facelets"] = observed
                            break
                        gan.get_quat()
                        time.sleep(.02)
                    else:
                        raise RuntimeError("GAN did not independently confirm solved facelets")
            else:
                telemetry.update(initial_facelets=initial, final_facelets=SOLVED, plan=[])
            telemetry["status"] = "solved"
    except (Exception, KeyboardInterrupt) as exc:
        telemetry["error"] = str(exc)
        raise
    finally:
        if telemetry["compute_ms"]:
            telemetry["mean_compute_ms"] = float(np.mean(telemetry["compute_ms"]))
        if telemetry["period_ms"]:
            periods = np.asarray(telemetry["period_ms"])
            telemetry["mean_period_ms"] = float(periods.mean())
            telemetry["jitter_p95_ms"] = float(np.percentile(np.abs(periods - 50), 95))
        write_json(out, telemetry)
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
