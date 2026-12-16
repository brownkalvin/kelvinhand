import time
import numpy as np
import pytest
from drivers.hand_driver import MockHandDriver, packet
from project import config


def test_packet():
    assert packet(1, 2, bytes((56, 2))).hex() == "ffff0104023802be"


def test_clamp_slew_and_stop():
    hand = MockHandDriver(config()["servo"]).connect()
    try:
        hand.set_torque(True)
        for _ in range(17):
            time.sleep(.05)
            target = hand.write_targets(np.full(8, 5))
            assert (target <= 1.57).all()
        assert np.max(hand.read_qpos()) > 1.3
        assert np.max(target) == pytest.approx(1.57)
        previous = target
        time.sleep(.05)
        target = hand.write_targets(np.full(8, -5))
        assert np.max(previous - target) <= .1250001
        hand.estop()
        assert not hand.armed
        with pytest.raises(RuntimeError):
            hand.write_targets(np.zeros(8))
    finally:
        hand.close()


def test_watchdog():
    hand = MockHandDriver(config()["servo"]).connect()
    try:
        hand.set_torque(True)
        assert hand.stop.wait(.20) is False
        assert hand.tripped and not hand.armed
    finally:
        hand.close()
