"""
synthetic_scene.py
==================
Generates physically-consistent synthetic scenes for controlled experiments.

A multi-marker board is rendered via cv2.aruco.GridBoard using the same
camera model (K, dist) that the estimator will use, so reprojection errors
reflect only estimation error, not rendering error.

Public API
----------
SyntheticBoard   : Board definition + rendering.
SceneParams      : Experiment parameters (pose, blur, noise, occlusion).
render_scene()   : Render one frame with a given SceneParams.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Board definition
# ---------------------------------------------------------------------------

class SyntheticBoard:
    """A synthetic ArUco GridBoard rendered at known ground-truth poses.

    Parameters
    ----------
    cols, rows      : Grid dimensions (markers).
    marker_size     : Physical side length (metres).
    marker_sep      : Gap between markers (metres).
    dict_name       : ArUco dictionary string.
    frame_w, frame_h: Output image dimensions (pixels).
    K               : Camera intrinsic matrix (3×3).
    dist            : Distortion coefficients (1×5).
    """

    def __init__(self,
                 cols        : int   = 3,
                 rows        : int   = 2,
                 marker_size : float = 0.05,
                 marker_sep  : float = 0.012,
                 dict_name   : str   = "DICT_6X6_250",
                 frame_w     : int   = 640,
                 frame_h     : int   = 640,
                 K           : Optional[np.ndarray] = None,
                 dist        : Optional[np.ndarray] = None):

        self.cols        = cols
        self.rows        = rows
        self.marker_size = marker_size
        self.marker_sep  = marker_sep
        self.frame_w     = frame_w
        self.frame_h     = frame_h

        dict_id          = getattr(cv2.aruco, dict_name)
        self.aruco_dict  = cv2.aruco.getPredefinedDictionary(dict_id)
        self.params      = cv2.aruco.DetectorParameters()

        # Board: GridBoard places markers in the XY plane, Z=0
        self.board = cv2.aruco.GridBoard(
            (cols, rows), marker_size, marker_sep, self.aruco_dict
        )

        # Camera defaults: 800px focal length, centred principal point
        self.K    = K    if K    is not None else np.array(
            [[800., 0., frame_w / 2],
             [0.,  800., frame_h / 2],
             [0.,   0.,  1.]], dtype=np.float64)
        self.dist = dist if dist is not None else np.zeros(5, dtype=np.float64)

        # Pre-compute board object points per marker ID
        board_corners_3d = self.board.getObjPoints()   # list of (4,1,3) per marker
        self._obj_pts = {}
        marker_ids = self.board.getIds()
        for i, mid in enumerate(marker_ids.flatten()):
            self._obj_pts[int(mid)] = board_corners_3d[i].reshape(4, 3)

    # ------------------------------------------------------------------

    def obj_pts_for_marker(self, marker_id: int) -> np.ndarray:
        """Return (4, 3) board-frame object points for a given marker ID."""
        return self._obj_pts[marker_id].copy()

    def all_marker_ids(self):
        return list(self._obj_pts.keys())

    # ------------------------------------------------------------------

    def render(self,
               rvec       : np.ndarray,
               tvec       : np.ndarray,
               blur_sigma : float = 0.0,
               noise_std  : float = 0.0,
               occlude_ids: Tuple[int, ...] = ()) -> np.ndarray:
        """Render the board at a given pose.

        Parameters
        ----------
        rvec        : Rodrigues rotation vector (3,).
        tvec        : Translation vector (3,), metres.
        blur_sigma  : Gaussian blur σ (0 = no blur).
        noise_std   : Additive Gaussian noise σ (0 = no noise).
        occlude_ids : Tuple of marker IDs to occlude (grey rectangle).

        Returns
        -------
        Grayscale scene image (H, W, 1) uint8.
        """
        H, W = self.frame_h, self.frame_w
        board_img = np.full((H, W), 200, dtype=np.uint8)  # grey background

        # Project each marker's corners and draw the marker
        for mid, obj_pts in self._obj_pts.items():
            img_pts, _ = cv2.projectPoints(
                obj_pts.reshape(-1, 3),
                np.asarray(rvec, np.float64).reshape(3, 1),
                np.asarray(tvec, np.float64).reshape(3, 1),
                self.K, self.dist
            )
            img_pts = img_pts.reshape(4, 2)

            # Skip if all points are out of frame
            if np.all(img_pts[:, 0] < 0) or np.all(img_pts[:, 0] > W) or \
               np.all(img_pts[:, 1] < 0) or np.all(img_pts[:, 1] > H):
                continue

            # Generate marker image and warp into frame
            # Estimate pixel size from projected corners
            side_px = int(np.mean([
                np.linalg.norm(img_pts[0] - img_pts[1]),
                np.linalg.norm(img_pts[1] - img_pts[2]),
            ]))
            side_px = max(side_px, 20)

            marker_img = cv2.aruco.generateImageMarker(self.aruco_dict, mid, side_px)

            src_pts = np.array([[0, 0], [side_px-1, 0],
                                 [side_px-1, side_px-1], [0, side_px-1]],
                                dtype=np.float32)
            dst_pts = img_pts.astype(np.float32)

            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(marker_img, M, (W, H),
                                          borderMode=cv2.BORDER_CONSTANT,
                                          borderValue=200)

            # Mask: only overwrite where warped is not background
            mask = cv2.warpPerspective(
                np.ones((side_px, side_px), dtype=np.uint8) * 255,
                M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            board_img[mask > 0] = warped[mask > 0]

        # Apply occlusion (grey rectangle over projected marker area)
        for mid in occlude_ids:
            if mid not in self._obj_pts:
                continue
            obj_pts = self._obj_pts[mid]
            img_pts, _ = cv2.projectPoints(
                obj_pts.reshape(-1, 3),
                np.asarray(rvec, np.float64).reshape(3, 1),
                np.asarray(tvec, np.float64).reshape(3, 1),
                self.K, self.dist
            )
            img_pts = img_pts.reshape(4, 2).astype(int)
            cv2.fillConvexPoly(board_img, img_pts, 200)

        # Gaussian blur
        if blur_sigma > 0:
            k = 2 * int(3 * blur_sigma) + 1
            board_img = cv2.GaussianBlur(board_img, (k, k), blur_sigma)

        # Additive Gaussian noise
        if noise_std > 0:
            noise = np.random.normal(0, noise_std, board_img.shape)
            board_img = np.clip(board_img.astype(np.float64) + noise,
                                 0, 255).astype(np.uint8)

        return board_img


# ---------------------------------------------------------------------------
# Scene parameters dataclass
# ---------------------------------------------------------------------------

@dataclass
class SceneParams:
    """Parameters for one synthetic scene."""
    rvec       : np.ndarray             # (3,) Rodrigues, ground truth
    tvec       : np.ndarray             # (3,) translation, metres
    blur_sigma : float  = 0.0
    noise_std  : float  = 0.0
    occlude_ids: Tuple  = field(default_factory=tuple)
    label      : str    = ""
