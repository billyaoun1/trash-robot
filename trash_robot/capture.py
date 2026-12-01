"""Live view of a real camera (head or gripper), for retuning the HSV ranges in vision.py.

    python3 -m trash_robot.capture             # head D435i
    python3 -m trash_robot.capture --gripper   # gripper D405 (also prints depth on click)

Shows the image with blobs of config.TARGETS boxed (head view: the bin's rod boxed in blue). Click a pixel to print its HSV
(hue 0-179, as in vision.COLOURS). Press s to save a frame to captures/, q to quit.
Only needs the camera (not stretch_body), so it can run alongside anything that isn't using the D435i.
Point the head down first if needed, e.g. with stretch_robot_keyboard_teleop.py.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from trash_robot import vision
from trash_robot.config import TARGETS
from trash_robot.real_robot import GripperCamera, HeadCamera

OUT = Path(__file__).resolve().parent.parent / "captures"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gripper", action="store_true", help="use the gripper D405 instead of the head camera")
    args = ap.parse_args()
    cam = GripperCamera() if args.gripper else HeadCamera()
    name = "gripper camera" if args.gripper else "head camera"
    frame = {"img": None, "depth": None}

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and frame["img"] is not None:
            h, s, v = cv2.cvtColor(frame["img"], cv2.COLOR_BGR2HSV)[y, x]
            extra = f"  depth={frame['depth'][y, x]:.3f} m" if frame["depth"] is not None else ""
            print(f"pixel ({x}, {y}): H={h} S={s} V={v}{extra}")

    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(name, on_click)
    try:
        while True:
            if args.gripper:
                img, frame["depth"] = cam.read_rgbd()
            else:
                img = cam.read()
            frame["img"] = img
            shown = img.copy()
            if args.gripper:   # what grasp.locate uses: one merged, filled outline per target
                for cls in TARGETS:
                    obj = vision.object_mask(img, cls)
                    if obj is None:
                        continue
                    contours, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(shown, contours, -1, (0, 255, 0), 2)
                    vs, us = obj.nonzero()
                    cv2.drawMarker(shown, (int(us.mean()), int(vs.mean())), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
                    cv2.putText(shown, cls, (int(us.min()), max(int(vs.min()) - 5, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            if not args.gripper:   # the bin's rod: the same rectangles patrol uses
                for rect in vision.find_rods(img):
                    box = np.int32(cv2.boxPoints(rect))
                    cv2.drawContours(shown, [box], -1, (255, 150, 0), 2)
                    cv2.putText(shown, "bin", tuple(int(v) for v in box.min(axis=0)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.4, (255, 150, 0), 1)
            for cls, (x0, y0, x1, y1) in ([] if args.gripper else vision.find_blobs(img)):
                cv2.rectangle(shown, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 1)
                cv2.putText(shown, cls, (int(x0), max(int(y0) - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
            cv2.imshow(name, shown)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                OUT.mkdir(exist_ok=True)
                path = OUT / f"{'gripper' if args.gripper else 'head'}_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(path), img)
                print("saved", path)
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
