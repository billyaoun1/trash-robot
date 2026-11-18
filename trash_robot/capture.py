"""Live view of the real head camera, for retuning the HSV ranges in vision.py.

    python3 -m trash_robot.capture

Shows the upright image with current detections. Click a pixel to print its HSV
(hue 0-179, as in vision.COLOURS). Press s to save a frame to captures/, q to quit.
Only needs the camera (not stretch_body), so it can run alongside anything that isn't using the D435i.
Point the head down first if needed, e.g. with stretch_robot_keyboard_teleop.py.
"""
import time
from pathlib import Path

import cv2

from trash_robot import vision
from trash_robot.real_robot import HeadCamera

OUT = Path(__file__).resolve().parent.parent / "captures"


def main():
    cam = HeadCamera()
    frame = {"img": None}

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and frame["img"] is not None:
            h, s, v = cv2.cvtColor(frame["img"], cv2.COLOR_BGR2HSV)[y, x]
            print(f"pixel ({x}, {y}): H={h} S={s} V={v}")

    cv2.namedWindow("head camera", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("head camera", on_click)
    try:
        while True:
            img = cam.read()
            frame["img"] = img
            shown = img.copy()
            for cls, (x0, y0, x1, y1) in vision.find_blobs(img):
                cv2.rectangle(shown, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 1)
                cv2.putText(shown, cls, (int(x0), max(int(y0) - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
            cv2.imshow("head camera", shown)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                OUT.mkdir(exist_ok=True)
                path = OUT / f"frame_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(path), img)
                print("saved", path)
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
