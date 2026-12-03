"""Live view of a real camera (head or gripper) with the YOLO trash detections boxed.

    python3 -m trash_robot.capture             # head D435i
    python3 -m trash_robot.capture --gripper   # gripper D405 (also prints depth on click)

Shows the image with detections of config.TARGETS boxed (class + confidence); in gripper mode
also the box grasp.locate would use; in head mode the bin's markers outlined in blue with their
ids (or the rod, if config.BIN_DETECTOR = "rod"). Click a pixel to
print its RGB and HSV (hue 0-179, as in vision.COLOURS; and its depth on the gripper camera).
Press s to save a frame to captures/, q to quit.
Only needs the camera (not stretch_body), so it can run alongside anything that isn't using the D435i.
Point the head down first if needed, e.g. with stretch_robot_keyboard_teleop.py.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from trash_robot import vision
from trash_robot.config import BIN_DETECTOR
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
            b, g, r = frame["img"][y, x]
            h, s, v = cv2.cvtColor(frame["img"][y:y + 1, x:x + 1], cv2.COLOR_BGR2HSV)[0, 0]
            extra = f"  depth={frame['depth'][y, x]:.3f} m" if frame["depth"] is not None else ""
            print(f"pixel ({x}, {y}): R={r} G={g} B={b}  H={h} S={s} V={v}{extra}")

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
            dets = vision.detect_trash(img)
            for i, d in enumerate(dets):
                x0, y0, x1, y1 = map(int, d.box)
                best = args.gripper and i == 0     # what grasp.locate uses: the most confident box
                cv2.rectangle(shown, (x0, y0), (x1, y1), (0, 0, 255) if best else (0, 255, 0), 2 if best else 1)
                cv2.putText(shown, f"{d.cls} {d.conf:.2f}", (x0, max(y0 - 3, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            if not args.gripper and BIN_DETECTOR == "marker":   # the bin's markers, as patrol sees them
                for m in vision.find_markers(img):
                    cv2.polylines(shown, [np.int32(m.corners)], True, (255, 150, 0), 2)
                    cv2.putText(shown, f"bin marker {m.id}", tuple(int(v) for v in m.corners.min(axis=0)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 150, 0), 1)
            elif not args.gripper:   # the old bin's rod: the same rectangles patrol uses
                for rect in vision.find_rods(img):
                    box = np.int32(cv2.boxPoints(rect))
                    cv2.drawContours(shown, [box], -1, (255, 150, 0), 2)
                    cv2.putText(shown, "bin", tuple(int(v) for v in box.min(axis=0)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.4, (255, 150, 0), 1)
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
