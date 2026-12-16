"""Background BLE transport for GAN Gen4 cubes and a 10 Hz mock.

Gen4 GATT, packet fields and overlapping AES framing follow the MIT-licensed
gan-web-bluetooth protocol reference, copyright Andy Fedotov.
"""
import argparse
import asyncio
from collections import deque
import ctypes as ct
import threading
import time
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

IDENTITY = np.array([1., 0., 0., 0.])
COMMAND_UUID = "0000fff5-0000-1000-8000-00805f9b34fb"
STATE_UUID = "0000fff6-0000-1000-8000-00805f9b34fb"
SERVICE_UUID = "00000010-0000-fff7-fff6-fff5fff4fff0"


def unit(q):
    value = np.asarray(q, dtype=float)
    norm = np.linalg.norm(value)
    if value.shape != (4,) or not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Expected a nonzero finite quaternion")
    return value / norm


def inverse(q):
    return np.asarray(q) * [1, -1, -1, -1]


def multiply(left, right):
    w, x, y, z = left
    a, b, c, d = right
    return np.array([w*a-x*b-y*c-z*d, w*b+x*a+y*d-z*c,
                     w*c-x*d+y*a+z*b, w*d+x*c-y*b+z*a])


def axis_angle(axis, degrees):
    angle = np.deg2rad(degrees) / 2
    return np.r_[np.cos(angle), np.asarray(axis) * np.sin(angle)]


class WindowsAES:
    def __init__(self, key, iv):
        self.iv = iv
        self.api = ct.WinDLL("bcrypt")
        self.algorithm = ct.c_void_p()
        self.key = ct.c_void_p()
        ptr, size = ct.c_void_p, ct.c_ulong
        self.api.BCryptOpenAlgorithmProvider.argtypes = [ct.POINTER(ptr), ct.c_wchar_p, ct.c_wchar_p, size]
        self.api.BCryptGenerateSymmetricKey.argtypes = [ptr, ct.POINTER(ptr), ptr, size, ptr, size, size]
        self.api.BCryptCloseAlgorithmProvider.argtypes = [ptr, size]
        self.api.BCryptDestroyKey.argtypes = [ptr]
        for method in (self.api.BCryptEncrypt, self.api.BCryptDecrypt):
            method.argtypes = [ptr, ptr, size, ptr, ptr, size, ptr, size, ct.POINTER(size), size]
        self.check(self.api.BCryptOpenAlgorithmProvider(ct.byref(self.algorithm), "AES", None, 0))
        try:
            self.check(self.api.BCryptGenerateSymmetricKey(
                self.algorithm, ct.byref(self.key), None, 0, ct.create_string_buffer(key), 16, 0))
        except BaseException:
            self.close()
            raise

    @staticmethod
    def check(status):
        if status:
            raise OSError(f"Windows BCrypt failed (0x{status & 0xffffffff:08x})")

    def block(self, data, decrypt):
        fn = self.api.BCryptDecrypt if decrypt else self.api.BCryptEncrypt
        destination, length = ct.create_string_buffer(16), ct.c_ulong()
        self.check(fn(self.key, ct.create_string_buffer(data), 16, None,
                      ct.create_string_buffer(self.iv), 16, destination, 16, ct.byref(length), 0))
        if length.value != 16:
            raise OSError("Unexpected AES output length")
        return destination.raw

    def packet(self, data, decrypt=False):
        if len(data) < 16:
            raise ValueError("Truncated GAN encrypted packet")
        buf = bytearray(data)
        offsets = (0,) if len(buf) == 16 else (0, len(buf) - 16)
        for offset in reversed(offsets) if decrypt else offsets:
            buf[offset:offset+16] = self.block(bytes(buf[offset:offset+16]), decrypt)
        return bytes(buf)

    def close(self):
        if self.key:
            self.api.BCryptDestroyKey(self.key)
            self.key = ct.c_void_p()
        if self.algorithm:
            self.api.BCryptCloseAlgorithmProvider(self.algorithm, 0)
            self.algorithm = ct.c_void_p()


def cube_cipher(address):
    salt = bytes.fromhex(address.replace(":", "").replace("-", ""))[::-1]
    if len(salt) != 6:
        raise ValueError("GAN BLE address must be six bytes")
    key = bytes.fromhex("01024228319116072005185442111253")
    iv = bytes.fromhex("11033228210176272095781432120243")
    return WindowsAES(*(
        bytes((byte + salt[i]) % 255 if i < 6 else byte for i, byte in enumerate(base))
        for base in (key, iv)))


class GanState:
    def __init__(self, cfg):
        self.frame = unit(cfg["frame_quat"])
        self.offset = IDENTITY.copy()
        self.raw = IDENTITY.copy()
        self.stamp = 0.0
        self.moves = deque()
        self.facelets = None
        self.facelets_stamp = 0.0
        self.error = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.worker = None

    def get_quat(self):
        with self.lock:
            if self.error:
                raise RuntimeError("GAN stream failed") from self.error
            return unit(multiply(self.offset, multiply(self.frame, self.raw))), self.stamp

    def rezero_gyro(self, reference_quat):
        with self.lock:
            if not self.stamp:
                raise RuntimeError("No gyro measurement to re-zero")
            self.offset = multiply(unit(reference_quat), inverse(multiply(self.frame, self.raw)))

    def pop_move_events(self):
        with self.lock:
            events = list(self.moves)
            self.moves.clear()
            return events

    def snapshot_facelets(self):
        with self.lock:
            return self.facelets

    def facelet_sample(self):
        with self.lock:
            return self.facelets, self.facelets_stamp

    def publish_quat(self, q):
        with self.lock:
            self.raw = unit(q)
            self.stamp = time.monotonic()

    def publish_move(self, move):
        with self.lock:
            if len(self.moves) >= 128:
                raise RuntimeError("GAN move consumer fell behind")
            self.moves.append(move)

    def start(self):
        self.worker = threading.Thread(target=self._thread, daemon=True)
        self.worker.start()
        return self

    def _thread(self):
        try:
            self._run()
        except Exception as exc:
            with self.lock:
                self.error = exc
                self.stamp = 0.0

    def close(self):
        self.stop.set()
        if self.worker:
            self.worker.join(timeout=2)


def bits(data, offset, count):
    start, end = offset // 8, (offset + count + 7) // 8
    if end > len(data):
        raise ValueError("Truncated GAN event")
    return (int.from_bytes(data[start:end], "big") >> (end * 8 - offset - count)) & ((1 << count) - 1)


def facelets(data):
    from kociemba.pykociemba.cubiecube import CubieCube
    corners = [bits(data, 32 + i * 3, 3) for i in range(7)]
    twists = [bits(data, 53 + i * 2, 2) for i in range(7)]
    edges = [bits(data, 69 + i * 4, 4) for i in range(11)]
    flips = [bits(data, 113 + i, 1) for i in range(11)]
    cube = CubieCube(corners + [28 - sum(corners)], twists + [(-sum(twists)) % 3],
                    edges + [66 - sum(edges)], flips + [sum(flips) % 2])
    if cube.verify() != 0:
        raise ValueError("GAN supplied invalid cubie state")
    return cube.toFaceCube().to_String()


class GanI4Client(GanState):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg
        self.serial = None
        self.refresh_facelets = threading.Event()

    def request_facelets(self):
        self.refresh_facelets.set()

    def handle_frame(self, data):
        kind = data[0]
        if kind == 0xEC:
            components = [bits(data, index, 16) for index in (16, 32, 48, 64)]
            self.publish_quat([(1 - 2 * (v >> 15)) * (v & 0x7fff) / 32767 for v in components])
        elif kind == 0xED:
            value = facelets(data)
            with self.lock:
                if self.serial is None:
                    self.serial = int.from_bytes(data[2:4], "little")
                self.facelets = value
                self.facelets_stamp = time.monotonic()
        elif kind == 1 and self.serial is not None:
            serial = int.from_bytes(data[6:8], "little")
            advance = (serial - self.serial) & 255
            if advance == 0:
                return
            if advance != 1:
                raise RuntimeError("GAN move sequence gap; re-read facelets before resuming")
            face = (2, 32, 8, 1, 16, 4).index(bits(data, 66, 6))
            direction = bits(data, 64, 2)
            if direction > 1:
                raise ValueError("Unsupported GAN move direction")
            self.serial = serial
            self.publish_move("URFDLB"[face] + ("'" if direction else ""))

    def _run(self):
        asyncio.run(self._listen())

    async def _listen(self):
        from bleak import BleakClient, BleakScanner
        address = self.cfg["address"]
        prefix = self.cfg["name_prefix"]

        def matches(device, adv):
            if address:
                return device.address.casefold() == address.casefold()
            return SERVICE_UUID in adv.service_uuids and (adv.local_name or device.name or "").startswith(prefix)

        device = await BleakScanner.find_device_by_filter(matches, timeout=8)
        if not device:
            raise RuntimeError("GAN Gen4 cube not detected. Set address and check Performance Mode.")
        cipher = cube_cipher(address or device.address)
        try:
            async with BleakClient(device, timeout=8) as client:
                def notification(_, encrypted):
                    try:
                        self.handle_frame(cipher.packet(encrypted, decrypt=True))
                    except Exception as exc:
                        with self.lock:
                            self.error = exc
                        self.stop.set()

                await client.start_notify(STATE_UUID, notification)
                state_request = cipher.packet(bytes.fromhex("dd0400ed") + bytes(16))
                await client.write_gatt_char(COMMAND_UUID, state_request, response=False)
                while not self.stop.is_set() and client.is_connected:
                    if self.refresh_facelets.is_set():
                        self.refresh_facelets.clear()
                        await client.write_gatt_char(COMMAND_UUID, state_request, response=False)
                    await asyncio.sleep(.05)
                if not self.stop.is_set():
                    raise RuntimeError("GAN BLE disconnected")
        finally:
            cipher.close()


class MockGanI4Client(GanState):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.target = IDENTITY.copy()
        self.pending = deque()
        self.samples = 0
        self.rng = np.random.default_rng(91)

    def emit(self, move=None, quaternion=None):
        with self.lock:
            if quaternion is not None:
                self.target = unit(quaternion)
            if move:
                self.pending.append(move)

    def _run(self):
        deadline = time.monotonic()
        while not self.stop.is_set():
            with self.lock:
                target = self.target.copy()
                events = list(self.pending)
                self.pending.clear()
            theta = self.rng.uniform(-3, 3)
            self.publish_quat(multiply(target, axis_angle([0, 0, 1], theta)))
            self.samples += 1
            for move in events:
                self.publish_move(move)
            deadline += .1
            self.stop.wait(max(0, deadline - time.monotonic()))


def main():
    from project import config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=8)
    args = parser.parse_args()
    client = GanI4Client(config()["gan"]).start()
    deadline, last_stamp, count, events = time.monotonic() + args.seconds, 0, 0, []
    try:
        while time.monotonic() < deadline:
            quat, stamp = client.get_quat()
            if stamp != last_stamp:
                count += 1
                last_stamp = stamp
            events += client.pop_move_events()
            time.sleep(.02)
        print(f"Gyro samples {count}; facelets {client.snapshot_facelets()}; moves {events}; quaternion {quat}")
        if not count or not client.snapshot_facelets():
            raise RuntimeError("Missing active Gen4 gyro or facelets")
    finally:
        client.close()


if __name__ == "__main__":
    main()
