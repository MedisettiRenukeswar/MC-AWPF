# utils.py
"""
Shared utility functions for the ArUco pose-estimation pipeline.

Public API
----------
load_camera_params(path)            -> K, dist, reproj_err
draw_axes(image, K, dist, rvec, tvec, length)  -> annotated image
rvec_to_euler(rvec)                 -> (roll_deg, pitch_deg, yaw_deg)
overlay_pose(image, tvec, rvec, marker_id, origin_px)  -> annotated image
refine_corners(gray, corners)       -> refined corners
compute_reprojection_error(corners_px, rvec, tvec, K, dist, marker_size) -> float
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List


# ---------------------------------------------------------------------------
# Camera calibration I/O
# ---------------------------------------------------------------------------

def load_camera_params(path: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """Load K (3x3) and dist (1x5) from a .npz file produced by cam.py or
    calibrate_camera.py.  Returns (K, dist, reproj_err)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Camera params file not found: {p}")
    data = np.load(str(p))
    if "K" not in data:
        raise KeyError(f"{p} does not contain key 'K'")
    K    = data["K"].astype(np.float64)
    dist = data["dist"].astype(np.float64) if "dist" in data else np.zeros(5, dtype=np.float64)
    reproj_err = float(data["reproj_err"]) if "reproj_err" in data else -1.0
    return K, dist, reproj_err


# ---------------------------------------------------------------------------
# Corner sub-pixel refinement
# ---------------------------------------------------------------------------

def refine_corners(gray: np.ndarray,
                   corners: List[np.ndarray],
                   win_size: int = 5) -> List[np.ndarray]:
    """Apply cv2.cornerSubPix to each detected ArUco marker's corners.

    Parameters
    ----------
    gray      : Single-channel grayscale image (uint8).
    corners   : List of corner arrays as returned by cv2.aruco.detectMarkers.
                Each element is shape (1, 4, 2).
    win_size  : Half-size of the sub-pixel search window (pixels).

    Returns
    -------
    List of refined corner arrays with the same shape convention.
    """
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = []
    for c in corners:
        pts = c.reshape(-1, 1, 2).astype(np.float32)
        pts = cv2.cornerSubPix(gray, pts, (win_size, win_size), (-1, -1), criteria)
        refined.append(pts.reshape(1, 4, 2))
    return refined


# ---------------------------------------------------------------------------
# 3-D axis drawing
# ---------------------------------------------------------------------------

def draw_axes(image: np.ndarray,
              K: np.ndarray,
              dist: np.ndarray,
              rvec: np.ndarray,
              tvec: np.ndarray,
              length: float = 0.05,
              axis_length: float = None,
              thickness: int = 2) -> np.ndarray:
    """Project and draw RGB (X=red, Y=green, Z=blue) axes onto *image*.

    Accepts ``axis_length`` as a legacy alias for ``length``.
    """
    if axis_length is not None:
        length = axis_length

    img = image.copy()
    axis_pts = np.float32([[length, 0, 0],
                            [0, length, 0],
                            [0, 0, length]]).reshape(-1, 3)
    origin   = np.float32([[0, 0, 0]]).reshape(-1, 3)

    imgpts_o, _ = cv2.projectPoints(origin,   rvec, tvec, K, dist)
    imgpts_a, _ = cv2.projectPoints(axis_pts, rvec, tvec, K, dist)

    o = tuple(int(v) for v in imgpts_o[0].ravel())

    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]   # BGR: X-red, Y-green, Z-blue
    for pt, col in zip(imgpts_a.reshape(-1, 2), colors):
        p = tuple(int(v) for v in pt.ravel())
        cv2.line(img, o, p, col, thickness)

    cv2.circle(img, o, 4, (0, 255, 255), -1)
    return img


# ---------------------------------------------------------------------------
# Rotation vector → Euler angles
# ---------------------------------------------------------------------------

def rvec_to_euler(rvec: np.ndarray) -> Tuple[float, float, float]:
    """Convert a Rodrigues rotation vector to (roll, pitch, yaw) in degrees.

    Convention:  ZYX Tait-Bryan angles (yaw→pitch→roll).
    All angles in degrees, range roll/pitch ∈ (-180, 180], yaw ∈ (-90, 90].

    Parameters
    ----------
    rvec : array-like, shape (3,) or (3,1).

    Returns
    -------
    (roll_deg, pitch_deg, yaw_deg) : float, float, float
    """
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))

    # ZYX decomposition
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        roll  = np.degrees(np.arctan2( R[2, 1],  R[2, 2]))
        pitch = np.degrees(np.arctan2(-R[2, 0],  sy))
        yaw   = np.degrees(np.arctan2( R[1, 0],  R[0, 0]))
    else:
        # Gimbal-lock fallback
        roll  = np.degrees(np.arctan2(-R[1, 2], R[1, 1]))
        pitch = np.degrees(np.arctan2(-R[2, 0], sy))
        yaw   = 0.0

    return float(roll), float(pitch), float(yaw)


# ---------------------------------------------------------------------------
# On-image pose text overlay
# ---------------------------------------------------------------------------

def overlay_pose(image: np.ndarray,
                 tvec: np.ndarray,
                 rvec: np.ndarray,
                 marker_id: int,
                 origin_px: Tuple[int, int],
                 font_scale: float = 0.45,
                 color: Tuple[int, int, int] = (0, 255, 255)) -> np.ndarray:
    """Overlay translation (cm) and Euler angles (deg) on *image*.

    Parameters
    ----------
    image     : BGR image to annotate (modified in-place on a copy).
    tvec      : Translation vector in metres, shape (3,) or (3,1).
    rvec      : Rodrigues rotation vector, shape (3,) or (3,1).
    marker_id : Integer marker ID (used as label prefix).
    origin_px : Pixel position of the marker origin for text placement.

    Returns
    -------
    Annotated copy of *image*.
    """
    img = image.copy()
    tv  = np.asarray(tvec, dtype=np.float64).ravel() * 100.0   # m → cm
    roll, pitch, yaw = rvec_to_euler(rvec)

    lines = [
        f"ID={marker_id}",
        f"x={tv[0]:+.1f} y={tv[1]:+.1f} z={tv[2]:+.1f} cm",
        f"r={roll:+.1f} p={pitch:+.1f} y={yaw:+.1f} deg",
    ]

    ox, oy = origin_px
    # Shift text block to stay inside image boundaries
    h, w = img.shape[:2]
    x0 = min(ox + 6, w - 180)
    y0 = max(oy - 10, 14)

    for i, line in enumerate(lines):
        y = y0 + i * 16
        # Shadow for readability
        cv2.putText(img, line, (x0 + 1, y + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, line, (x0, y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# Reprojection error
# ---------------------------------------------------------------------------

def compute_reprojection_error(corners_px: np.ndarray,
                                rvec: np.ndarray,
                                tvec: np.ndarray,
                                K: np.ndarray,
                                dist: np.ndarray,
                                marker_size: float) -> float:
    """Compute mean per-corner reprojection error (pixels) for one marker.

    Parameters
    ----------
    corners_px  : Detected corners, shape (4, 2) — TL, TR, BR, BL (ArUco order).
    rvec        : Rodrigues rotation vector (3,).
    tvec        : Translation vector (3,), same units as marker_size.
    K, dist     : Camera intrinsics.
    marker_size : Physical side length of the marker (metres).

    Returns
    -------
    Mean reprojection error in pixels.
    """
    half = marker_size / 2.0
    # ArUco corner order: TL, TR, BR, BL
    obj_pts = np.array([[-half,  half, 0.0],
                        [ half,  half, 0.0],
                        [ half, -half, 0.0],
                        [-half, -half, 0.0]], dtype=np.float64)

    proj, _ = cv2.projectPoints(obj_pts,
                                 np.asarray(rvec, np.float64).reshape(3, 1),
                                 np.asarray(tvec, np.float64).reshape(3, 1),
                                 K, dist)
    proj = proj.reshape(4, 2)
    errors = np.linalg.norm(proj - corners_px.reshape(4, 2), axis=1)
    return float(errors.mean())
