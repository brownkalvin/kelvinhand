"""Overhead camera capture and millimeter centroid estimation."""
import argparse
import threading
import time
import numpy as np
import cv2


def project(points, transform):
    return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(-1, 1, 2), transform).reshape(-1, 2)


def homography(image, palm):
    image, palm = (np.asarray(points, np.float32) for points in (image, palm))
    if (image.shape != (4, 2) or palm.shape != (4, 2) or
        not cv2.isContourConvex(image) or not cv2.isContourConvex(palm)):
        raise ValueError("Four corresponding corners must follow the same perimeter order")
    matrix = cv2.getPerspectiveTransform(image, palm)
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("Degenerate camera calibration")
    return matrix


def open_camera(cfg):
    cv2.setNumThreads(1)
    cam = cv2.VideoCapture(cfg["index"], cv2.CAP_DSHOW)
    try:
        if not cam.isOpened():
            raise OSError(f"Cannot open camera {cfg['index']} with DirectShow")
        for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, cfg["width"]),
                            (cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"]),
                            (cv2.CAP_PROP_FPS, cfg["fps"])):
            cam.set(prop, value)
        for prop, value in ((cv2.CAP_PROP_AUTO_EXPOSURE, .25), (cv2.CAP_PROP_AUTO_WB, 0),
                            (cv2.CAP_PROP_EXPOSURE, cfg["exposure"]),
                            (cv2.CAP_PROP_WB_TEMPERATURE, cfg["white_balance"])):
            if not cam.set(prop, value):
                raise OSError(f"Camera would not accept manual property {prop}")
        if (round(cam.get(cv2.CAP_PROP_FRAME_WIDTH)) != cfg["width"] or
            round(cam.get(cv2.CAP_PROP_FRAME_HEIGHT)) != cfg["height"] or
            abs(cam.get(cv2.CAP_PROP_FPS) - cfg["fps"]) > 1):
            raise OSError("Camera did not negotiate the configured resolution and frame rate")
        return cam
    except BaseException:
        cam.release()
        raise


class PalmXYTracker:
    def __init__(self, transform, cfg=None):
        self.transform = np.asarray(transform, np.float64)
        if (self.transform.shape != (3, 3) or not np.isfinite(self.transform).all()
                or abs(np.linalg.det(self.transform)) < 1e-12):
            raise ValueError("Expected an invertible 3 × 3 camera homography")
        self.cfg = cfg
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.worker = None
        self.latest = (0., 0., False, 0.)
        self.last_ms = 0.

    def centroid(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        colored = cv2.inRange(hsv, (0, 78, 75), (179, 255, 255))
        white = cv2.inRange(hsv, (0, 0, 205), (179, 76, 255))
        mask = cv2.bitwise_or(colored, white)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
            if cv2.contourArea(contour) < 300:
                continue
            mm = project(cv2.convexHull(contour), self.transform)
            area = cv2.contourArea(mm)
            if not 1050 <= area <= 4600:
                continue
            moments = cv2.moments(mm)
            x, y = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
            if 30 <= x <= 155 and abs(y) <= 65:
                candidates.append((float(x), float(y)))
        return (*candidates[0], True) if len(candidates) == 1 else (0., 0., False)

    def get_xy(self):
        with self.lock:
            return self.latest

    def start(self):
        cam = open_camera(self.cfg)
        self.worker = threading.Thread(target=self._capture, args=(cam,), daemon=True)
        self.worker.start()
        return self

    def _capture(self, cam):
        try:
            while not self.stop.is_set():
                ok, frame = cam.read()
                stamp = time.monotonic()
                if not ok:
                    break
                result = self.centroid(frame)
                with self.lock:
                    self.latest = (*result, stamp)
                    self.last_ms = (time.monotonic() - stamp) * 1000
        finally:
            cam.release()
            with self.lock:
                self.latest = (0., 0., False, 0.)

    def close(self):
        self.stop.set()
        if self.worker:
            self.worker.join(timeout=1)


class MockPalmXYTracker(PalmXYTracker):
    def __init__(self, x_mm=68., y_mm=22.):
        pixels = [[95, 48], [550, 74], [531, 439], [83, 414]]
        palm = [[30, -65], [155, -65], [155, 65], [30, 65]]
        super().__init__(homography(pixels, palm))
        self.reverse_transform = np.linalg.inv(self.transform)
        self.xy = (x_mm, y_mm)
        self.square = np.array([[-28, -28], [28, -28], [28, 28], [-28, 28]])

    def start(self):
        cv2.setNumThreads(1)
        self._render_frame()
        self.worker = threading.Thread(target=self._render, daemon=True)
        self.worker.start()
        return self

    def _render_frame(self):
        with self.lock:
            center = self.xy
        frame = np.full((480, 640, 3), 43, np.uint8)
        corners = project(self.square + center, self.reverse_transform)
        cv2.fillConvexPoly(frame, np.rint(corners).astype(np.int32), (46, 190, 60))
        result = self.centroid(frame)
        with self.lock:
            if center == self.xy:
                self.latest = (*result, time.monotonic())

    def _render(self):
        while not self.stop.wait(1 / 30):
            self._render_frame()

    def center(self):
        with self.lock:
            self.xy = (93., 2.)
        self._render_frame()


def synthetic_test():
    cv2.setNumThreads(1)
    rng = np.random.default_rng(129)
    palm = np.array([[35., -65.], [155., -65.], [155., 65.], [35., 65.]])
    square = np.array([[-28, -28], [28, -28], [28, 28], [-28, 28]])
    errors, timings = [], []
    for i, center in enumerate(((83., -16.), (94., 0.), (106., 17.))):
        pixels = np.array([[107+i*8, 65], [542, 72+i*15], [506-i*12, 424], [83, 411-i*12]])
        matrix = homography(pixels, palm)
        frame = np.full((480, 640, 3), 43, np.uint8)
        quad = project(square + center, np.linalg.inv(matrix))
        cv2.fillConvexPoly(frame, np.rint(quad).astype(np.int32), (46, 190, 60))
        noise = rng.normal(0, 5, frame.shape)
        frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
        tracker = PalmXYTracker(matrix)
        for _ in range(15):
            start = time.perf_counter()
            x, y, valid = tracker.centroid(frame)
            timings.append((time.perf_counter() - start) * 1000)
        assert valid, f"Synthetic view {i+1} did not yield a unique centroid"
        errors.append(float(np.linalg.norm(np.array(center) - [x, y])))
    result = {"errors_mm": errors, "max_error_mm": max(errors),
              "mean_processing_ms": float(np.mean(timings))}
    assert result["max_error_mm"] < 1, result
    assert result["mean_processing_ms"] < 5, result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    import json
    print(json.dumps(synthetic_test()))


if __name__ == "__main__":
    main()
