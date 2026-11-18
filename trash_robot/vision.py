"""Find trash by colour in the head camera image and place it on the floor.

Image conventions: the D435i head camera is mounted sideways. MuJoCo renders a "raw" 424x240
image; the sim hands us an "upright" one (raw rotated 90 deg clockwise, 240x424). Detection works
on the upright image; geometry on raw pixels in the optical frame (x right, y down, z forward).
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from trash_robot.config import TARGETS

RAW_W, RAW_H, FOVY_DEG = 424, 240, 42   # head camera render size / vertical fov in the sim


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole model of the *raw* (sideways) image."""
    w: int
    h: int
    fx: float
    fy: float
    cx: float
    cy: float


_F = 0.5 * RAW_H / math.tan(math.radians(FOVY_DEG) / 2)
SIM_CAMERA = Intrinsics(RAW_W, RAW_H, _F, _F, RAW_W / 2, RAW_H / 2)

# HSV ranges (OpenCV hue 0-179), measured on renders of the scene. Floor/robot have ~0 saturation.
COLOURS = {
    "can":    [((0, 120, 50), (8, 255, 255)), ((172, 120, 50), (179, 255, 255))],  # red wraps around
    "orange": [((10, 150, 60), (30, 255, 255))],
    "block":  [((108, 120, 60), (126, 255, 255))],                                 # saturated blue
    "bottle": [((84, 35, 65), (106, 150, 255))],                                   # pale translucent blue
    # Real pencil case, measured H=178 S=192 V=240 on the head camera. Red: wraps around 179 -> 0.
    "pencil_case": [((170, 110, 110), (179, 255, 255)), ((0, 110, 110), (4, 255, 255))],
}
RADIUS = {"bottle": 0.033, "can": 0.033, "orange": 0.038, "block": 0.03,          # m: floor contact
          "pencil_case": 0.04}                                                     # -> centre


@dataclass
class Detection:
    cls: str
    box: tuple          # upright-image pixels (x0, y0, x1, y1)
    xy: np.ndarray      # position on the floor, world frame (m)


_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def colour_mask(bgr: np.ndarray, cls: str) -> np.ndarray:
    """0/255 mask of pixels in the colour range of `cls`, speckle removed."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLOURS[cls]:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL)


def find_blobs(bgr: np.ndarray, classes=None) -> list[tuple[str, tuple]]:
    """(class, box) for each coloured blob in an upright BGR image. classes defaults to config.TARGETS."""
    kernel = _KERNEL
    found = []
    for cls in (TARGETS if classes is None else classes):
        mask = colour_mask(bgr, cls)
        # Generous dilation joins pieces of one object (the bottle's near-white cap splits it in two).
        mask = cv2.dilate(mask, kernel, iterations=4)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, w, h, area in stats[1:]:
            if area >= 20 and w < bgr.shape[1] / 2:            # tiny = noise, very wide = sky
                found.append((cls, (x + 4, y + 4, x + w - 4, y + h - 4)))  # undo dilation
    return found


def floor_position(box: tuple, cls: str, T_world_cam: np.ndarray,
                   cam: Intrinsics = SIM_CAMERA) -> np.ndarray | None:
    """Where an object on the floor is, from where its box sits in the image.

    The bottom of the box is where the object touches the floor. Cast the camera ray through that
    pixel down to the floor (z = 0), then step on by the object's radius to reach its centre.
    """
    x0, y0, x1, y1 = box
    u, v = y1, cam.h - (x0 + x1) / 2          # upright bottom-centre -> raw pixel
    ray = T_world_cam[:3, :3] @ np.array([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, 1.0])
    origin = T_world_cam[:3, 3]
    if ray[2] >= 0:                           # pointing at or above the horizon
        return None
    hit = origin[:2] + ray[:2] * (-origin[2] / ray[2])
    return hit + ray[:2] / np.linalg.norm(ray[:2]) * RADIUS[cls]


def detect(bgr: np.ndarray, T_world_cam: np.ndarray, cam: Intrinsics = SIM_CAMERA,
           classes=None) -> list[Detection]:
    out = []
    for cls, box in find_blobs(bgr, classes):
        xy = floor_position(box, cls, T_world_cam, cam)
        if xy is not None:
            out.append(Detection(cls, box, xy))
    return out


def draw(bgr: np.ndarray, dets: list[Detection]) -> np.ndarray:
    img = bgr.copy()
    for d in dets:
        x0, y0, x1, y1 = map(int, d.box)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 1)
        cv2.putText(img, f"{d.cls} ({d.xy[0]:.2f},{d.xy[1]:.2f})", (x0, max(y0 - 3, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 0), 1)
    return img
