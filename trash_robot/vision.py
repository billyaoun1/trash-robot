"""Find trash (YOLO waste model) in the head camera image and place it on the floor.

Image conventions: the D435i head camera is mounted sideways. MuJoCo renders a "raw" 424x240
image; the sim hands us an "upright" one (raw rotated 90 deg clockwise, 240x424). Detection works
on the upright image; geometry on raw pixels in the optical frame (x right, y down, z forward).
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from trash_robot.config import DETECT_CONF, MODEL_FILE, OBJECT_RADIUS, TARGETS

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


# HSV ranges (OpenCV hue 0-179). Only the bin is found by colour now; trash comes from the YOLO model.
COLOURS = {
    # Bin: the light-brown rod across the middle of the grey fabric bucket. Measured H=25 S=10 V=255
    # on the head camera: nearly white. find_rods keeps only long thin rectangles of this colour.
    # Pure white/grey (H=0) doesn't match.
    "bin": [((18, 0, 225), (32, 35, 255))],
}


@dataclass
class Detection:
    cls: str            # one of the model's classes (config.TARGETS)
    box: tuple          # upright-image pixels (x0, y0, x1, y1)
    xy: np.ndarray      # position on the floor, world frame (m); NaN if not placed
    conf: float = 1.0   # model confidence


_model = None


def detect_trash(bgr: np.ndarray, conf: float = DETECT_CONF, classes=None) -> list[Detection]:
    """YOLO waste detections (class, box, confidence) in a BGR image, most confident first.

    classes defaults to config.TARGETS. No camera pose is given, so xy is NaN; detect() places them.
    """
    global _model
    if _model is None:                        # load once, not every frame (and import lazily: slow)
        from ultralytics import YOLO
        _model = YOLO(str(MODEL_FILE))
    classes = TARGETS if classes is None else classes
    result = _model.predict(bgr, conf=conf, verbose=False)[0]
    out = []
    for (x0, y0, x1, y1), c, p in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(),
                                      result.boxes.conf.cpu().numpy()):
        cls = result.names[int(c)]
        if cls in classes:
            out.append(Detection(cls, (float(x0), float(y0), float(x1), float(y1)),
                                 np.full(2, np.nan), float(p)))
    return sorted(out, key=lambda d: -d.conf)


def object_mask(bgr: np.ndarray, cls: str | None = None, conf: float = DETECT_CONF) -> np.ndarray | None:
    """Close-up camera (gripper): 0/255 mask of the box of the best trash detection, or None.

    Prefers a detection of `cls` (the head camera's label), but takes any trash class: the label
    can change from up close. The box includes some floor; grasp.locate drops it using depth.
    """
    dets = detect_trash(bgr, conf)
    if not dets:
        return None
    same = [d for d in dets if d.cls == cls]
    x0, y0, x1, y1 = map(int, (same or dets)[0].box)
    mask = np.zeros(bgr.shape[:2], np.uint8)
    mask[max(y0, 0):y1, max(x0, 0):x1] = 255
    return mask


_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def colour_mask(bgr: np.ndarray, cls: str, despeckle=True) -> np.ndarray:
    """0/255 mask of pixels in the colour range of `cls`, speckle removed (unless despeckle=False,
    for thin things like the bin's rod, which a 3x3 opening would erase at a distance)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLOURS[cls]:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL) if despeckle else mask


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


def floor_position(box: tuple, T_world_cam: np.ndarray,
                   cam: Intrinsics = SIM_CAMERA, radius: float = OBJECT_RADIUS) -> np.ndarray | None:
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
    return hit + ray[:2] / np.linalg.norm(ray[:2]) * radius


def detect(bgr: np.ndarray, T_world_cam: np.ndarray, cam: Intrinsics = SIM_CAMERA,
           classes=None) -> list[Detection]:
    """Trash in an upright head-camera image, each placed on the floor (world frame)."""
    out = []
    for d in detect_trash(bgr, classes=classes):
        xy = floor_position(d.box, T_world_cam, cam)
        if xy is not None:
            d.xy = xy
            out.append(d)
    return out


def draw(bgr: np.ndarray, dets: list[Detection]) -> np.ndarray:
    img = bgr.copy()
    for d in dets:
        x0, y0, x1, y1 = map(int, d.box)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 1)
        cv2.putText(img, f"{d.cls} {d.conf:.2f} ({d.xy[0]:.2f},{d.xy[1]:.2f})", (x0, max(y0 - 3, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 0), 1)
    return img
