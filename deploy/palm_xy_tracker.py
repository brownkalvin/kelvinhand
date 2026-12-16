"""Track the cube on a calibrated overhead palm plane."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class PalmReading:
    x_mm: float | None
    y_mm: float | None
    visible: bool
    timestamp: float


def calibrate_homography(image_points, palm_points_mm):
    """Map four coplanar reference points from image pixels to palm millimetres."""
    pixels = np.asarray(image_points, dtype=np.float32)
    palm = np.asarray(palm_points_mm, dtype=np.float32)
    if pixels.shape != (4, 2) or palm.shape != (4, 2):
        raise ValueError("Enter four corresponding image and palm-plane points")
    if not np.isfinite(pixels).all() or not np.isfinite(palm).all():
        raise ValueError("Calibration points must be finite")
    for points in (pixels, palm):
        if len(cv2.convexHull(points)) != 4:
            raise ValueError("Choose four distinct corners of a convex quadrilateral")
    transform = cv2.getPerspectiveTransform(pixels, palm)
    if not np.isfinite(transform).all() or abs(np.linalg.det(transform)) < 1e-12:
        raise ValueError("Calibration is degenerate")
    return transform


class PalmXYTracker:
    """Segment a saturated sticker cluster against the dark palm and surroundings."""

    def __init__(self, homography, *, saturation_min=55, value_min=65, area_min=80):
        self.homography = np.asarray(homography, dtype=np.float64)
        self.saturation_min = saturation_min
        self.value_min = value_min
        self.area_min = area_min
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._reading = PalmReading(None, None, False, time.monotonic())
        self.rejected_settings = ()

    def measure(self, frame, timestamp=None):
        timestamp = time.monotonic() if timestamp is None else timestamp
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, self.saturation_min, self.value_min), (179, 255, 255))
        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return PalmReading(None, None, False, timestamp)
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < self.area_min:
            return PalmReading(None, None, False, timestamp)
        # Compute the centroid on the palm plane, where area is proportional to mm².
        palm_contour = cv2.perspectiveTransform(contour.astype(np.float32), self.homography)
        if not np.isfinite(palm_contour).all():
            return PalmReading(None, None, False, timestamp)
        moments = cv2.moments(palm_contour)
        if not moments["m00"]:
            return PalmReading(None, None, False, timestamp)
        return PalmReading(moments["m10"] / moments["m00"], moments["m01"] / moments["m00"],
                           True, timestamp)

    def start(self, camera, *, exposure, white_balance):
        """Start capture, using manual exposure and white balance controls."""
        if self._thread is not None:
            raise RuntimeError("Capture is already running")
        source = cv2.VideoCapture(camera)
        if not source.isOpened():
            source.release()
            raise RuntimeError(f"Could not open camera {camera}")
        settings = (
            ("fps", cv2.CAP_PROP_FPS, 30),
            ("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE, 0.25),
            ("exposure", cv2.CAP_PROP_EXPOSURE, exposure),
            ("auto_white_balance", cv2.CAP_PROP_AUTO_WB, 0),
            ("white_balance", cv2.CAP_PROP_WB_TEMPERATURE, white_balance),
        )
        self.rejected_settings = tuple(name for name, prop, value in settings if not source.set(prop, value))
        self._stop.clear()
        self._thread = threading.Thread(target=self._capture, args=(source,), daemon=True)
        self._thread.start()

    def _capture(self, source):
        try:
            while not self._stop.is_set():
                ok, frame = source.read()
                reading = self.measure(frame) if ok else PalmReading(None, None, False, time.monotonic())
                with self._lock:
                    self._reading = reading
                if not ok:
                    self._stop.wait(1 / 30)
        finally:
            source.release()

    def latest(self):
        with self._lock:
            return self._reading

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                raise RuntimeError("Camera read did not return while stopping")
            self._thread = None


def self_test():
    pixels = np.array([[105, 88], [520, 62], [560, 405], [70, 430]], dtype=np.float32)
    palm = np.array([[0, 0], [150, 0], [150, 105], [0, 105]], dtype=np.float32)
    transform = calibrate_homography(pixels, palm)
    tracker = PalmXYTracker(transform)
    assert not tracker.measure(np.full((480, 640, 3), 28, np.uint8)).visible
    errors = []
    for x, y in ((32, 25), (82, 52), (113, 78)):
        frame = np.full((480, 640, 3), 28, np.uint8)
        corners = np.array([[[x - 12, y - 12], [x + 12, y - 12],
                             [x + 12, y + 12], [x - 12, y + 12]]], dtype=np.float32)
        polygon = cv2.perspectiveTransform(corners, np.linalg.inv(transform)).reshape(-1, 2)
        cv2.fillConvexPoly(frame, np.rint(polygon).astype(np.int32), (70, 165, 215))
        reading = tracker.measure(frame)
        assert reading.visible
        errors.append(float(np.hypot(reading.x_mm - x, reading.y_mm - y)))
    maximum = max(errors)
    print(json.dumps({"centroid_errors_mm": errors, "max_centroid_error_mm": maximum}))
    return maximum < 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--exposure", type=float)
    parser.add_argument("--white-balance", type=float)
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.calibration is None or args.exposure is None or args.white_balance is None:
        parser.error("Capture requires --calibration, --exposure, and --white-balance")
    points = json.loads(args.calibration.read_text())
    tracker = PalmXYTracker(calibrate_homography(points["image_points"], points["palm_points_mm"]))
    tracker.start(args.camera, exposure=args.exposure, white_balance=args.white_balance)
    if tracker.rejected_settings:
        print("Camera rejected controls " + ", ".join(tracker.rejected_settings), flush=True)
    try:
        while True:
            print(tracker.latest(), flush=True)
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        return True
    finally:
        tracker.close()


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
