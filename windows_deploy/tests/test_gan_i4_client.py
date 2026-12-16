import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from drivers.gan_i4_client import (GanI4Client, GanState, MockGanI4Client, WindowsAES,
                                   axis_angle, cube_cipher, multiply)
from project import config


def test_frame_alignment_and_rezero():
    client = GanState({"frame_quat": axis_angle([0, 0, 1], 90)})
    raw = axis_angle([1, 0, 0], 35)
    client.publish_quat(raw)
    np.testing.assert_allclose(client.get_quat()[0], multiply(client.frame, raw))
    reference = axis_angle([0, 1, 0], 15)
    client.rezero_gyro(reference)
    np.testing.assert_allclose(client.get_quat()[0], reference, atol=1e-10)


def test_mock_rate_and_event_queue():
    client = MockGanI4Client(config()["gan"]).start()
    try:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(client.emit, ["U"] * 12))
        time.sleep(.52)
        assert client.pop_move_events() == ["U"] * 12
        assert 5 <= client.samples <= 7
        assert client.get_quat()[1] > 0
        assert client.pop_move_events() == []
    finally:
        client.close()


def test_bcrypt_and_gen4():
    aes = WindowsAES(bytes(range(16)), bytes(16))
    try:
        plaintext = bytes.fromhex("00112233445566778899aabbccddeeff")
        assert aes.block(plaintext, False).hex() == "69c4e0d86a7b0430d8cdb78070b4c55a"
    finally:
        aes.close()
    aes = cube_cipher("AA:BB:CC:DD:EE:01")
    try:
        frame = bytes.fromhex("ec097fff000000000000") + bytes(10)
        assert aes.packet(aes.packet(frame), decrypt=True) == frame
        client = GanI4Client(config()["gan"])
        client.handle_frame(frame)
        np.testing.assert_allclose(client.get_quat()[0], [1, 0, 0, 0])
        client.serial = 255
        client.handle_frame(bytes.fromhex("010700000001000042"))
        assert client.pop_move_events() == ["U'"]
    finally:
        aes.close()

def test_solved_facelet_frame():
    client = GanI4Client(config()["gan"])
    message = int.from_bytes(bytes.fromhex("ed100100") + bytes(16), "big")
    for offset, width, seq in ((32, 3, range(7)), (69, 4, range(11))):
        for i, value in enumerate(seq):
            message |= value << (160 - offset - width * (i + 1))
    client.handle_frame(message.to_bytes(20, "big"))
    assert client.snapshot_facelets() == "".join(face * 9 for face in "URFDLB")
    assert client.serial == 1
