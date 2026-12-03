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


def object_mask(bgr: np.ndarray, cls: str | None = None, conf: float = DETECT_CONF,
                max_area_frac: float | None = None) -> np.ndarray | None:
    """Close-up camera (gripper): 0/255 mask of the box of the best trash detection, or None.

    Prefers a detection of `cls` (the head camera's label), but takes any trash class: the label
    can change from up close. The box includes some floor; grasp.locate drops it using depth.
    max_area_frac: ignore boxes covering more than this fraction of the image (e.g. the robot's own base).
    """
    dets = detect_trash(bgr, conf)
    if max_area_frac is not None:
        h, w = bgr.shape[:2]
        dets = [d for d in dets
                if (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) <= max_area_frac * w * h]
    if not dets:
        return None
    same = [d for d in dets if d.cls == cls]
    x0, y0, x1, y1 = map(int, (same or dets)[0].box)
    mask = np.zeros(bgr.shape[:2], np.uint8)
    mask[max(y0, 0):y1, max(x0, 0):x1] = 255
    return mask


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
