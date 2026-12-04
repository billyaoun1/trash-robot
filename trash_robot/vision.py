"""Find trash (YOLO waste model) in the head camera image and place it on the floor.

Image conventions: the D435i head camera is mounted sideways. MuJoCo renders a "raw" 424x240
image; the sim hands us an "upright" one (raw rotated 90 deg clockwise, 240x424). Detection works
on the upright image; geometry on raw pixels in the optical frame (x right, y down, z forward).
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from trash_robot.config import (BIN_HALF_DEPTH, BIN_MARKER_DICT, BIN_MARKER_IDS, BIN_MARKER_SIZE,
                                BIN_RIM_ABOVE_MARKER, DETECT_CONF, MODEL_FILE, OBJECT_RADIUS, TARGETS)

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
    seen_from: np.ndarray | None = None     # where the camera was for this look, world frame (m), if known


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


# --- The bin's markers (ArUco) ---------------------------------------------------------------------

@dataclass
class Marker:
    id: int
    corners: np.ndarray     # 4x2 pixels: the marker's own top-left, top-right, bottom-right, bottom-left
    area: float             # px^2: bigger = closer = more trustworthy


MARKER_UPSCALE = 2          # detect on the image enlarged this much: the head image is only 424x240
_detect_markers = None


def _marker_detector():
    """detect(gray) -> (corners, ids), for whichever cv2.aruco API this OpenCV build has."""
    global _detect_markers
    if _detect_markers is None:
        if not hasattr(cv2, "aruco"):
            raise RuntimeError("This OpenCV has no cv2.aruco: needs opencv >= 4.7 or opencv-contrib-python.")
        a = cv2.aruco
        new_api = hasattr(a, "ArucoDetector")                           # OpenCV >= 4.7
        params = a.DetectorParameters() if new_api else a.DetectorParameters_create()
        params.adaptiveThreshWinSizeMin = 3
        params.minMarkerPerimeterRate = 0.02                            # small, far-away markers
        params.cornerRefinementMethod = a.CORNER_REFINE_SUBPIX          # the pose needs good corners
        if new_api:
            detector = a.ArucoDetector(a.getPredefinedDictionary(getattr(a, BIN_MARKER_DICT)), params)
            _detect_markers = lambda grey: detector.detectMarkers(grey)[:2]
        else:
            dictionary = a.Dictionary_get(getattr(a, BIN_MARKER_DICT))
            _detect_markers = lambda grey: a.detectMarkers(grey, dictionary, parameters=params)[:2]
    return _detect_markers


def find_markers(bgr: np.ndarray, ids=BIN_MARKER_IDS) -> list[Marker]:
    """The bin's ArUco markers in an image (any orientation: works on the sideways raw head image)."""
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    if MARKER_UPSCALE != 1:
        grey = cv2.resize(grey, None, fx=MARKER_UPSCALE, fy=MARKER_UPSCALE, interpolation=cv2.INTER_CUBIC)
    corners, found = _marker_detector()(grey)
    out = []
    for c, i in zip(corners, [] if found is None else found.ravel()):
        if int(i) in ids:
            c = (c.reshape(4, 2) + 0.5) / MARKER_UPSCALE - 0.5           # back to original pixel centres
            out.append(Marker(int(i), c, float(cv2.contourArea(c.astype(np.float32)))))
    return out


def not_on_markers(dets: list, markers: list[Marker], pad: float = 4.0) -> list:
    """Trash detections, minus any whose box covers the middle of one of the bin's markers. The YOLO
    model likes to call the marker sheets (and the bin behind them) Paper or Plastic; without this
    the robot would try to pick up the bin. dets and markers must come from the same image."""
    centres = [m.corners.mean(axis=0) for m in markers]
    return [d for d in dets
            if not any(d.box[0] - pad <= c[0] <= d.box[2] + pad and d.box[1] - pad <= c[1] <= d.box[3] + pad
                       for c in centres)]


def marker_pose(m: Marker, size: float, cam: Intrinsics, T: np.ndarray):
    """(centre xyz, outward unit normal xyz, corners 4x3), in T's frame, of a marker of known size.

    T is the camera's optical-frame pose, m.corners are in the pixels `cam` describes. A small flat
    square fits two different tilts almost equally well; the marker is taped to an upright side, so
    of the two we take the one that stands more upright (normal closest to horizontal).
    """
    h = size / 2
    square = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)   # marker frame: x right, y up, z out
    K = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]], np.float64)
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(square, m.corners.astype(np.float32), K, None,
                                             flags=cv2.SOLVEPNP_IPPE_SQUARE)
    best = None
    for rvec, tvec in zip(rvecs, tvecs):
        T_cam_marker = np.eye(4)
        T_cam_marker[:3, :3], T_cam_marker[:3, 3] = cv2.Rodrigues(rvec)[0], np.ravel(tvec)
        T_marker = T @ T_cam_marker
        if best is None or abs(T_marker[2, 2]) < abs(best[2, 2]):        # [2, 2] = the normal's z
            best = T_marker
    corners = (best @ np.c_[square, np.ones(4)].T)[:3].T
    return best[:3, 3], best[:3, 2], corners


def find_bin_markers(raw: np.ndarray, cam: Intrinsics, T_world_cam: np.ndarray, verbose=False):
    """The bin from its markers in one raw head frame: (centre xy, rim height, weight) or None.

    Each marker sits on a side of the bin, so the centre is BIN_HALF_DEPTH behind its face. Several
    markers in view (a corner-on look) are averaged, weighted by their size in the image.
    """
    xys, tops, weights = [], [], []
    for m in find_markers(raw):
        centre, normal, corners = marker_pose(m, BIN_MARKER_SIZE, cam, T_world_cam)
        flat = float(np.linalg.norm(normal[:2]))
        if verbose:
            print(f"    marker {m.id}: {m.area:.0f} px^2, centre ({centre[0]:+.2f}, {centre[1]:+.2f}, {centre[2]:.2f}), "
                  f"normal {np.degrees(np.arcsin(np.clip(abs(normal[2]), 0, 1))):.0f} deg off upright")
        if flat < 0.7:                           # more than ~45 deg off upright: a bad fit, not our bin
            continue
        xys.append(centre[:2] - normal[:2] / flat * BIN_HALF_DEPTH)
        tops.append(np.sort(corners[:, 2])[-2:].mean() + BIN_RIM_ABOVE_MARKER)
        weights.append(m.area)
    if not xys:
        return None
    return np.average(xys, axis=0, weights=weights), float(np.average(tops, weights=weights)), float(sum(weights))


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
