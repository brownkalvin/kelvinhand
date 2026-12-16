"""Pick four corners and one independent check point on the camera image."""
import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from project import ROOT, config
from vision.palm_xy_tracker import homography, open_camera, project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corners", nargs=8, type=float, required=True, metavar="MM")
    parser.add_argument("--check-point", nargs=2, type=float, required=True, metavar="MM")
    args = parser.parse_args()
    settings = config()["camera"]
    camera = open_camera(settings)
    name = "Click corners 1-4 and check point 5. R resets. Esc cancels."
    clicks = []
    try:
        cv2.namedWindow(name)
        def click(event, x, y, *_):
            if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 5:
                clicks.append((x, y))
        cv2.setMouseCallback(name, click)
        while len(clicks) < 5:
            ok, frame = camera.read()
            if not ok:
                raise OSError("Camera stopped streaming")
            for index, point in enumerate(clicks, 1):
                cv2.circle(frame, point, 4, (0, 255, 0), -1)
                cv2.putText(frame, str(index), point, cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
            cv2.imshow(name, frame)
            key = cv2.waitKey(10)
            if key == 27:
                return 1
            if key == ord("r"):
                clicks.clear()
        matrix = homography(clicks[:4], np.reshape(args.corners, (4, 2)))
        estimated = project([clicks[4]], matrix)[0]
        error = float(np.linalg.norm(estimated - args.check_point))
        print(f"Independent check point error {error:.3f} mm")
        if error >= 1:
            raise ValueError("Reprojection exceeds 1 mm. Check reference height and click order.")
        path = ROOT / settings["homography"]
        np.save(path, matrix, allow_pickle=False)
        print(f"Saved {path}")
        return 0
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
