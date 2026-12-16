"""SCSCL serial driver and deterministic first-order mock."""
import msvcrt
import struct
import threading
import time

import numpy as np
import serial

DT = 0.05
TORQUE = 40
GOAL = 42
POSITION = 56


def packet(servo_id, instruction, payload=b""):
    body = bytes((servo_id, len(payload) + 2, instruction)) + payload
    return b"\xff\xff" + body + bytes((~sum(body) & 255,))


def emergency_key():
    while msvcrt.kbhit():
        if msvcrt.getwch() in (" ", "\x1b"):
            return True
    return False


class HandDriver:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ids = tuple(cfg["ids"])
        self.zero = np.asarray(cfg["zero_ticks"], dtype=float)
        self.signs = np.asarray(cfg["signs"], dtype=float)
        self.home = np.asarray(cfg["home_rad"], dtype=float)
        self.scale = float(cfg["ticks_per_rad"])
        self.low, self.high = map(float, cfg["hard_limits_rad"])
        self.slew = float(cfg["max_slew_rad_s"])
        self.timeout = float(cfg["watchdog_s"])
        if (len(self.ids) != 8 or len(set(self.ids)) != 8 or
            any(type(i) is not int or not 1 <= i <= 253 for i in self.ids) or
            any(v.shape != (8,) or not np.isfinite(v).all() for v in (self.zero, self.signs, self.home)) or
            not np.isin(self.signs, [-1, 1]).all() or not np.isfinite([self.scale, self.slew]).all() or
            not 0 < self.scale or not 0 < self.slew or not -1.57 <= self.low < self.high <= 1.57 or
            not 0 < self.timeout <= 0.150 or not ((self.low <= self.home) & (self.home <= self.high)).all()):
            raise ValueError("Invalid servo configuration")
        endpoints = self.zero[:, None] + self.signs[:, None] * self.scale * np.array([self.low, self.high])
        if (endpoints < 0).any() or (endpoints > 1023).any():
            raise ValueError("Joint limits exceed the calibrated tick range")
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.worker = None
        self.bus = None
        self.armed = False
        self.tripped = False
        self.last_target = self.home.copy()
        self.last_command = 0.0

    def _connect(self):
        if not self.cfg["port"]:
            raise ValueError("Set the Waveshare COM port in config")
        self.bus = serial.Serial(self.cfg["port"], self.cfg["baud"], timeout=0.010, write_timeout=0.020)
        self.bus.reset_input_buffer()

    def connect(self):
        self._connect()
        try:
            self._torque(False)
            self.read_qpos()
        except BaseException:
            self.close()
            raise
        self.worker = threading.Thread(target=self._monitor, daemon=True)
        self.worker.start()
        return self

    def _monitor(self):
        while not self.stop.wait(0.010):
            if emergency_key():
                self.estop()
            with self.lock:
                if self.armed and time.monotonic() - self.last_command >= self.timeout:
                    self.estop()

    def _broadcast(self, instruction, payload):
        frame = packet(254, instruction, payload)
        if self.bus.write(frame) != len(frame):
            raise OSError("Incomplete serial write")

    def _torque(self, enabled):
        if self.bus is not None:
            self._broadcast(3, bytes((TORQUE, int(enabled))))

    def _degrees(self):
        ticks = []
        for servo_id in self.ids:
            self.bus.reset_input_buffer()
            request = packet(servo_id, 2, bytes((POSITION, 2)))
            if self.bus.write(request) != len(request):
                raise OSError("Incomplete serial read request")
            reply = self.bus.read(8)
            if (len(reply) != 8 or reply[:5] != bytes((255, 255, servo_id, 4, 0)) or
                (sum(reply[2:]) & 255) != 255):
                raise OSError(f"Invalid SCS0009 position response from ID {servo_id}: {reply.hex()}")
            ticks.append(int.from_bytes(reply[5:7], "big"))
        if max(ticks) > 1023:
            raise OSError("Invalid SCS0009 position")
        return (np.array(ticks) - self.zero) / self.scale * self.signs

    def _targets(self, target):
        ticks = np.rint(self.zero + self.signs * target * self.scale).astype(int)
        payload = bytes((GOAL, 6)) + b"".join(
            struct.pack(">BHHH", servo_id, tick, 0, max(1, int(self.slew * self.scale)))
            for servo_id, tick in zip(self.ids, ticks)
        )
        self._broadcast(0x83, payload)

    def read_qpos(self):
        with self.lock:
            try:
                return self._degrees().astype(np.float32)
            except (OSError, serial.SerialException):
                if self.armed:
                    self.estop()
                raise

    def set_torque(self, enabled):
        with self.lock:
            if not enabled:
                self.armed = False
                self._torque(False)
                return
            if self.tripped or not self.cfg.get("calibrated"):
                raise RuntimeError("Torque requires calibrated hardware and a fresh E-stop state")
            measured = self.read_qpos().astype(float)
            if ((measured < self.low) | (measured > self.high)).any():
                raise RuntimeError("Measured joint outside software travel")
            self.last_target = measured
            try:
                self._targets(measured)
                self._torque(True)
            except BaseException:
                self.estop()
                raise
            self.last_command = time.monotonic()
            self.armed = True

    def write_targets(self, ctrl_8):
        target = np.asarray(ctrl_8, dtype=float)
        if target.shape != (8,) or not np.isfinite(target).all():
            raise ValueError("Servo target must contain eight finite angles")
        with self.lock:
            now = time.monotonic()
            if self.armed and now - self.last_command >= self.timeout:
                self.estop()
            if not self.armed:
                raise RuntimeError("Servo torque is off")
            delta = np.clip(target, self.low, self.high) - self.last_target
            limit = self.slew * min(DT, max(0, now - self.last_command))
            safe = self.last_target + np.clip(delta, -limit, limit)
            try:
                self._targets(safe)
            except BaseException:
                self.estop()
                raise
            self.last_target = safe
            self.last_command = now
            return safe.copy()

    def go_home(self):
        deadline = time.monotonic() + (self.high - self.low) / self.slew + 1
        while time.monotonic() < deadline:
            self.write_targets(self.home)
            if np.max(np.abs(self.read_qpos() - self.home)) < 0.02:
                return
            time.sleep(DT)
        self.estop()
        raise TimeoutError("Neutral position did not settle")

    def estop(self):
        with self.lock:
            self.tripped = True
            self.set_torque(False)

    def close(self):
        self.stop.set()
        try:
            self.set_torque(False)
        finally:
            if self.worker and self.worker is not threading.current_thread():
                self.worker.join(timeout=0.2)
            if self.bus is not None:
                self.bus.close()
                self.bus = None


class MockHandDriver(HandDriver):
    def __init__(self, cfg):
        super().__init__({**cfg, "calibrated": True})
        self.position = self.home.copy()
        self.goal = self.home.copy()
        self.updated = time.monotonic()

    def _connect(self):
        pass

    def _torque(self, enabled):
        if not enabled:
            self.goal = self._degrees().copy()

    def _degrees(self):
        now = time.monotonic()
        elapsed = now - self.updated
        self.updated = now
        delta = (self.goal - self.position) * (-np.expm1(-elapsed / 0.075))
        self.position += np.clip(delta, -self.slew * elapsed, self.slew * elapsed)
        return self.position.copy()

    def _targets(self, target):
        self._degrees()
        self.goal = target.copy()
