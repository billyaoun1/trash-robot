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
    # Real pencil case: H=178 S=192 V=240 (head camera), H=5 S=157 V=243 in the middle (gripper
    # camera). Red wraps around 179 -> 0, so two ranges.
    "pencil_case": [((168, 100, 100), (179, 255, 255)), ((0, 100, 100), (10, 255, 255))],
    # Bin: the light-brown rod across the middle of the grey fabric bucket. Measured H=25 S=10 V=255
    # on the head camera: nearly white. find_rods keeps only long thin rectangles of this colour.
    # Pure white/grey (H=0) doesn't match.
    "bin": [((18, 0, 225), (32, 35, 255))],
}
RADIUS = {"bottle": 0.033, "can": 0.033, "orange": 0.038, "block": 0.03,          # m: floor contact
          "pencil_case": 0.04}                                                     # -> centre


@dataclass
class Detection:
    cls: str
    box: tuple          # upright-image pixels (x0, y0, x1, y1)
    xy: np.ndarray      # position on the floor, world frame (m)


_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def colour_mask(bgr: np.ndarray, cls: str, despeckle=True) -> np.ndarray:
    """0/255 mask of pixels in the colour range of `cls`, speckle removed (unless despeckle=False,
    for thin things like the bin's rod, which a 3x3 opening would erase at a distance)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLOURS[cls]:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL) if despeckle else mask


def find_blobs(bgr: np.ndarray, classes=None) -> list[tuple[str, tuple]]:
    """(class, box) for each coloured blob in an upright BGR image. classes defaults to config.TARGETS."""
    kernel = _KERNEL
    found = []
    for cls in (TARGETS if classes is None else classes):
        mask = colour_mask(bgr, cls)
        # Generous dilation joins pieces of one object (the bottle's near-white cap splits it in two).
        mask = cv2.dilate(mask, kernel, iterations=4)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes = [(x + 4, y + 4, x + w - 4, y + h - 4)                   # undo dilation
                 for x, y, w, h, area in stats[1:] if area >= 20 and w < bgr.shape[1] / 2]  # noise / sky
        found += [(cls, b) for b in merge_boxes(boxes)]
    return found


def merge_boxes(boxes, gap=6):
    """Merge boxes that overlap or are within `gap` px: patches of one object become one box."""
    boxes = [list(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] - gap <= b[2] and b[0] - gap <= a[2] and a[1] - gap <= b[3] and b[1] - gap <= a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(b) for b in boxes]


def object_mask(bgr: np.ndarray, cls: str, min_area=200, despeckle=True) -> np.ndarray | None:
    """One filled mask of the biggest `cls` object, or None (gripper camera; head camera for the bin).

    Patches of one object (glare, seams, shadows split the colour mask) are joined by a closing
    sized to the image, and holes inside the outline are filled, so the centre and long axis come
    from the whole object, not its biggest fragment.
    """
    mask = colour_mask(bgr, cls, despeckle)
    k = max(5, int(0.03 * max(bgr.shape[:2])) | 1)                      # ~19 px at 640x480
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < min_area:
        return None
    out = np.zeros_like(mask)
    cv2.drawContours(out, [biggest], -1, 255, thickness=cv2.FILLED)    # filled: no holes
    return out


ROD_MIN_ASPECT = 4.0     # long side / short side of the rod's rectangle (1.5 ft x 1 in is 18)
ROD_MIN_LENGTH = 20      # px: long side
ROD_MIN_FILL = 0.4       # patch area / rectangle area: a rod fills its box, a scattered patch doesn't


def find_rods(bgr: np.ndarray) -> list[tuple]:
    """Long thin rectangles of the bin rod's colour, longest first, as OpenCV rotated rects
    ((cx, cy), (w, h), angle). Patches touching the image edge are skipped (can't tell their shape)."""
    mask = colour_mask(bgr, "bin", despeckle=False)                      # thin rod: don't erase it
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = mask.shape
    rods = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue
        rect = cv2.minAreaRect(c)
        long_, short = max(rect[1]), max(min(rect[1]), 1.0)
        if (long_ >= ROD_MIN_LENGTH and long_ / short >= ROD_MIN_ASPECT
                and cv2.contourArea(c) >= ROD_MIN_FILL * long_ * short):
            rods.append(rect)
    return sorted(rods, key=lambda r: -max(r[1]))


def rect_mask(shape, rect) -> np.ndarray:
    """0/255 mask of a rotated rect."""
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.int32(cv2.boxPoints(rect))], 255)
    return m


def mask_points(mask: np.ndarray, depth: np.ndarray, cam: Intrinsics, T: np.ndarray,
                near=0.07, far=4.0) -> np.ndarray:
    """Nx3 points (in T's frame) of the mask's pixels that have depth in [near, far].

    mask/depth are in the camera's own (unrotated) pixels, matching `cam`; T is the optical frame's pose.
    """
    vs, us = np.nonzero(mask)
    z = depth[vs, us]
    ok = (z > near) & (z < far)
    us, vs, z = us[ok], vs[ok], z[ok]
    pts = np.stack([(us - cam.cx) / cam.fx * z, (vs - cam.cy) / cam.fy * z, z, np.ones_like(z)])
    return (T @ pts)[:3].T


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
