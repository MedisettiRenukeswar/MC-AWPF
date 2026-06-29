"""
pose_fusion.py
==============
Adaptive Weighted Pose Fusion (AWPF) for Multi-Marker ArUco Systems.

Research Contribution
---------------------
Standard ArUco pose estimation returns one independent 6-DoF pose per
detected marker.  When multiple markers are visible, practitioners
typically use only the closest / largest marker or pick arbitrarily.
This discards information and is fragile under partial occlusion, blur,
or varying distances.

AWPF addresses this by:

1. Estimating a per-marker quality score from reprojection error.
2. Weighting each pose estimate by inverse reprojection variance.
3. Fusing translation and rotation in SO(3) using geodesic interpolation.
4. Performing RANSAC-style outlier rejection before fusion.
5. Reporting a fused uncertainty estimate (covariance approximation).

Theoretical Basis
-----------------
Under Gaussian corner-detection noise σ_u, the reprojection error of a
correctly detected marker approximately follows:

    ε_i ~ σ_u * √(N_corners / J_condition_number)

where J is the Jacobian of the PnP residuals.  We use the empirical
reprojection error as a proxy and set the weight:

    w_i = 1 / (ε_i + ε_floor)²

ensuring numerical stability even when ε_i ≈ 0 (perfect detection).
The fused translation is then:

    t̂ = Σ w_i · t_i / Σ w_i

Rotation fusion uses the Lie-algebra mean (log-space averaging on SO(3)):

    R̂ = exp( Σ w_i · log(R_i) / Σ w_i )

Public API
----------
MarkerPose               : Dataclass for a single-marker pose result.
PoseFusion               : Fuses a list of MarkerPose into one estimate.
AdaptiveWeightedPoseFusion.fuse()  : Main entry point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EPSILON_FLOOR = 1e-3   # pixels — prevents infinite weight for perfect fits
RANSAC_REPROJ_THRESH = 2.0  # pixels — inlier threshold for outlier rejection
MIN_INLIERS = 2             # minimum inliers required to accept fused pose


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class MarkerPose:
    """6-DoF pose estimate for a single detected marker.

    Attributes
    ----------
    marker_id   : Integer marker ID.
    rvec        : Rodrigues rotation vector (3,).
    tvec        : Translation vector (3,), metres.
    reproj_err  : Mean per-corner reprojection error, pixels.
    weight      : Fusion weight (set by PoseFusion).
    inlier      : Whether this marker was accepted by outlier rejection.
    corners_px  : Detected 2-D corner coordinates (4, 2).
    """
    marker_id  : int
    rvec       : np.ndarray
    tvec       : np.ndarray
    reproj_err : float
    weight     : float = 0.0
    inlier     : bool  = True
    corners_px : Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class FusedPose:
    """Fused 6-DoF pose from multiple markers.

    Attributes
    ----------
    rvec            : Fused Rodrigues rotation vector (3,).
    tvec            : Fused translation vector (3,), metres.
    n_markers       : Number of markers used.
    n_inliers       : Number of inlier markers after RANSAC.
    mean_reproj_err : Weighted mean reprojection error, pixels.
    tvec_std        : Standard deviation of individual tvec estimates (3,).
    method          : String label of fusion method used.
    """
    rvec            : np.ndarray
    tvec            : np.ndarray
    n_markers       : int
    n_inliers       : int
    mean_reproj_err : float
    tvec_std        : np.ndarray
    method          : str = "AWPF"


# ---------------------------------------------------------------------------
# SO(3) utilities
# ---------------------------------------------------------------------------

def _log_SO3(R: np.ndarray) -> np.ndarray:
    """Matrix logarithm of a rotation matrix R ∈ SO(3) → ω ∈ so(3) (3-vector)."""
    rvec, _ = cv2.Rodrigues(R)
    return rvec.ravel()


def _exp_so3(omega: np.ndarray) -> np.ndarray:
    """Matrix exponential: ω ∈ so(3) → R ∈ SO(3)."""
    R, _ = cv2.Rodrigues(omega.reshape(3, 1))
    return R


def weighted_rotation_mean(rvecs: List[np.ndarray],
                            weights: np.ndarray) -> np.ndarray:
    """Compute the weighted Fréchet mean of rotations on SO(3).

    Uses iterative gradient descent on the Lie algebra (log-space mean).
    Convergence is guaranteed for rotations within a π/2 geodesic ball.

    Parameters
    ----------
    rvecs   : List of Rodrigues vectors, each shape (3,).
    weights : Non-negative weights, normalised internally.

    Returns
    -------
    Fused Rodrigues vector (3,).
    """
    if len(rvecs) == 1:
        return rvecs[0].ravel().copy()

    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()

    Rs = [_exp_so3(np.asarray(rv, np.float64).ravel()) for rv in rvecs]

    # Initialise mean as weighted log-space average (one-shot approximation)
    omega_init = sum(w[i] * _log_SO3(Rs[i]) for i in range(len(Rs)))
    R_mean = _exp_so3(omega_init)

    # Refine with iterative gradient step (max 20 iterations)
    for _ in range(20):
        delta = np.zeros(3)
        for i, R in enumerate(Rs):
            e = _log_SO3(R_mean.T @ R)   # error in tangent space
            delta += w[i] * e
        if np.linalg.norm(delta) < 1e-9:
            break
        R_mean = R_mean @ _exp_so3(delta)

    rvec_mean, _ = cv2.Rodrigues(R_mean)
    return rvec_mean.ravel()


# ---------------------------------------------------------------------------
# Core fusion class
# ---------------------------------------------------------------------------

class AdaptiveWeightedPoseFusion:
    """Fuse multiple single-marker pose estimates into one robust 6-DoF pose.

    Parameters
    ----------
    epsilon_floor      : Minimum reprojection error used in weight formula (px).
    ransac_thresh      : Maximum reprojection deviation for inlier acceptance (px).
    min_inliers        : Minimum number of inliers to return a valid pose.
    use_outlier_reject : Whether to run RANSAC-style rejection.
    """

    def __init__(self,
                 epsilon_floor      : float = EPSILON_FLOOR,
                 ransac_thresh      : float = RANSAC_REPROJ_THRESH,
                 min_inliers        : int   = MIN_INLIERS,
                 use_outlier_reject : bool  = True):
        self.epsilon_floor      = epsilon_floor
        self.ransac_thresh      = ransac_thresh
        self.min_inliers        = min_inliers
        self.use_outlier_reject = use_outlier_reject

    # ------------------------------------------------------------------
    # Weight computation
    # ------------------------------------------------------------------

    def compute_weights(self, poses: List[MarkerPose]) -> np.ndarray:
        """Assign inverse-variance weights based on reprojection error.

        w_i = 1 / (ε_i + ε_floor)²

        Parameters
        ----------
        poses : List of MarkerPose with reproj_err set.

        Returns
        -------
        Normalised weights, shape (N,).
        """
        errs = np.array([p.reproj_err for p in poses], dtype=np.float64)
        raw  = 1.0 / (errs + self.epsilon_floor) ** 2
        return raw / raw.sum()

    # ------------------------------------------------------------------
    # RANSAC-style outlier rejection
    # ------------------------------------------------------------------

    def ransac_reject(self, poses: List[MarkerPose]) -> List[MarkerPose]:
        """Mark outlier markers by comparing each tvec to the median tvec.

        A marker is an outlier if its translation is more than
        ransac_thresh * median_distance from the median translation.

        Parameters
        ----------
        poses : Weighted list of MarkerPose.

        Returns
        -------
        Updated list with .inlier flags set.
        """
        if len(poses) < 3:
            for p in poses:
                p.inlier = True
            return poses

        tvecs  = np.array([p.tvec.ravel() for p in poses])
        median = np.median(tvecs, axis=0)
        dists  = np.linalg.norm(tvecs - median, axis=1)

        # Threshold: median + 2*MAD (robust scale estimator)
        mad    = np.median(np.abs(dists - np.median(dists)))
        thresh = np.median(dists) + 2.0 * mad + 0.002  # 2mm minimum

        for i, p in enumerate(poses):
            p.inlier = bool(dists[i] <= thresh)

        # Fall back to all inliers if too many rejected
        n_in = sum(p.inlier for p in poses)
        if n_in < self.min_inliers:
            for p in poses:
                p.inlier = True

        return poses

    # ------------------------------------------------------------------
    # Main fusion entry point
    # ------------------------------------------------------------------

    def fuse(self, poses: List[MarkerPose]) -> Optional[FusedPose]:
        """Fuse a list of single-marker poses into one robust estimate.

        Parameters
        ----------
        poses : List of MarkerPose with rvec, tvec, reproj_err filled in.

        Returns
        -------
        FusedPose or None if fewer than min_inliers valid poses.
        """
        if not poses:
            return None

        # Assign weights
        weights = self.compute_weights(poses)
        for p, w in zip(poses, weights):
            p.weight = float(w)

        # Outlier rejection
        if self.use_outlier_reject:
            poses = self.ransac_reject(poses)

        inliers = [p for p in poses if p.inlier]
        if len(inliers) < self.min_inliers:
            # Fall back to best single marker
            best = min(poses, key=lambda p: p.reproj_err)
            return FusedPose(
                rvec=best.rvec.ravel().copy(),
                tvec=best.tvec.ravel().copy(),
                n_markers=len(poses),
                n_inliers=1,
                mean_reproj_err=best.reproj_err,
                tvec_std=np.zeros(3),
                method="single_best_fallback",
            )

        # Recompute weights on inliers only
        inlier_weights = self.compute_weights(inliers)
        for p, w in zip(inliers, inlier_weights):
            p.weight = float(w)

        w_arr = np.array([p.weight for p in inliers])

        # Fused translation
        tvecs      = np.array([p.tvec.ravel() for p in inliers])
        tvec_fused = (w_arr[:, None] * tvecs).sum(axis=0)
        tvec_std   = np.sqrt(
            (w_arr[:, None] * (tvecs - tvec_fused) ** 2).sum(axis=0)
        )

        # Fused rotation (Lie-algebra mean)
        rvecs      = [p.rvec for p in inliers]
        rvec_fused = weighted_rotation_mean(rvecs, w_arr)

        # Weighted mean reprojection error
        reproj_mean = float(
            np.sum(w_arr * np.array([p.reproj_err for p in inliers]))
        )

        return FusedPose(
            rvec=rvec_fused,
            tvec=tvec_fused,
            n_markers=len(poses),
            n_inliers=len(inliers),
            mean_reproj_err=reproj_mean,
            tvec_std=tvec_std,
            method="AWPF",
        )


# ---------------------------------------------------------------------------
# Convenience: detect + fuse in one call
# ---------------------------------------------------------------------------

def detect_and_fuse(frame: np.ndarray,
                    aruco_dict,
                    params: cv2.aruco.DetectorParameters,
                    K: np.ndarray,
                    dist: np.ndarray,
                    marker_size: float,
                    board_obj_pts_fn=None,
                    fusioner: Optional[AdaptiveWeightedPoseFusion] = None,
                    subpix: bool = True) -> Tuple[List[MarkerPose], Optional[FusedPose]]:
    """Detect ArUco markers and fuse their poses.

    Parameters
    ----------
    frame           : BGR input image.
    aruco_dict      : Predefined ArUco dictionary.
    params          : DetectorParameters.
    K, dist         : Camera intrinsics.
    marker_size     : Physical side length (metres).
    board_obj_pts_fn: Callable(marker_id) -> (4,3) object points array.
                      If None, uses flat-marker model (all z=0).
    fusioner        : AdaptiveWeightedPoseFusion instance (created if None).
    subpix          : Whether to apply cornerSubPix refinement.

    Returns
    -------
    (marker_poses, fused_pose)
    """
    from utils import refine_corners, compute_reprojection_error

    if fusioner is None:
        fusioner = AdaptiveWeightedPoseFusion()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)

    if ids is None or len(ids) == 0:
        return [], None

    if subpix:
        corners = refine_corners(gray, corners)

    # Default object points: flat marker centred at origin
    half = marker_size / 2.0
    default_obj = np.array([[-half, half, 0], [half, half, 0],
                             [half, -half, 0], [-half, -half, 0]], np.float64)

    marker_poses: List[MarkerPose] = []
    for c, mid in zip(corners, ids.flatten()):
        img_pts = c.reshape(4, 2).astype(np.float64)
        obj_pts = board_obj_pts_fn(int(mid)) if board_obj_pts_fn else default_obj

        ok, rv, tv = cv2.solvePnP(obj_pts, img_pts, K, dist,
                                   flags=cv2.SOLVEPNP_IPPE_SQUARE
                                   if board_obj_pts_fn is None
                                   else cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue

        reproj = compute_reprojection_error(img_pts, rv, tv, K, dist, marker_size)
        marker_poses.append(MarkerPose(
            marker_id  = int(mid),
            rvec       = rv.ravel().copy(),
            tvec       = tv.ravel().copy(),
            reproj_err = reproj,
            corners_px = img_pts,
        ))

    fused = fusioner.fuse(marker_poses) if len(marker_poses) >= 1 else None
    return marker_poses, fused
