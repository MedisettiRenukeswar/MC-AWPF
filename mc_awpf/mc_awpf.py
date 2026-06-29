"""
mc_awpf/mc_awpf.py  (v2 - corrected architecture)
===================================================
Multi-Camera Adaptive Weighted Pose Fusion (MC-AWPF).

Architecture (corrected)
-------------------------
Level 1 – Per-marker quality scoring (flat IPPE_SQUARE):
  Each marker's solvePnP with IPPE_SQUARE gives a low-reproj-error
  quality score.  This score is used ONLY for weighting, not as the
  primary pose estimate.

Level 2 – Per-camera global pose:
  board.matchImagePoints + global solvePnP gives the accurate camera pose.
  Reliability score combines: n_visible, mean_reproj (from IPPE_SQUARE),
  mean_angle, mean_area_px.

Level 3 – Multi-camera fusion:
  Transform each camera pose to world frame → reliability-weighted fusion
  with camera-level RANSAC outlier rejection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pose_fusion import (
    AdaptiveWeightedPoseFusion, MarkerPose, FusedPose,
    weighted_rotation_mean,
)
from utils import refine_corners, compute_reprojection_error


# ── CameraRig ───────────────────────────────────────────────────────────────

@dataclass
class CameraRig:
    n_cameras : int
    K         : List[np.ndarray]
    dist      : List[np.ndarray]
    T_cw      : List[np.ndarray]
    labels    : List[str] = field(default_factory=list)

    def pose_cam_to_world(self, c, rvec_c, tvec_c):
        T_wc = np.linalg.inv(self.T_cw[c])
        R_c, _ = cv2.Rodrigues(np.asarray(rvec_c).reshape(3,1))
        t_c    = np.asarray(tvec_c).reshape(3,1)
        R_w    = T_wc[:3,:3] @ R_c
        t_w    = T_wc[:3,:3] @ t_c + T_wc[:3,[3]]
        rv_w,_ = cv2.Rodrigues(R_w)
        return rv_w.ravel(), t_w.ravel()

    @classmethod
    def from_json(cls, path):
        d = json.loads(Path(path).read_text())
        n = d['n_cameras']
        return cls(n,
                   [np.array(d['K'][c],    np.float64) for c in range(n)],
                   [np.array(d['dist'][c], np.float64) for c in range(n)],
                   [np.array(d['T_cw'][c], np.float64) for c in range(n)],
                   d.get('labels', [f'cam{c}' for c in range(n)]))

    def to_json(self, path):
        d = {'n_cameras': self.n_cameras,
             'K':    [self.K[c].tolist()    for c in range(self.n_cameras)],
             'dist': [self.dist[c].tolist() for c in range(self.n_cameras)],
             'T_cw': [self.T_cw[c].tolist() for c in range(self.n_cameras)],
             'labels': self.labels or [f'cam{c}' for c in range(self.n_cameras)]}
        Path(path).write_text(json.dumps(d, indent=2))


# ── Observation dataclasses ─────────────────────────────────────────────────

@dataclass
class CameraObservation:
    cam_idx        : int
    marker_poses   : List[MarkerPose]
    global_rvec    : Optional[np.ndarray]  = None   # board pose in cam frame
    global_tvec    : Optional[np.ndarray]  = None
    world_rvec     : Optional[np.ndarray]  = None   # transformed to world frame
    world_tvec     : Optional[np.ndarray]  = None
    reliability    : float = 0.0
    n_visible      : int   = 0
    mean_reproj    : float = 999.0
    mean_area_px   : float = 0.0
    mean_angle_deg : float = 90.0
    is_camera_inlier: bool = False


# ── Reliability model ───────────────────────────────────────────────────────

class ReliabilityModel:
    def __init__(self, n_markers_total=6, ref_area_px=2500.0):
        self.n_total   = n_markers_total
        self.ref_area  = ref_area_px

    def score(self, n_visible, mean_reproj, mean_angle, mean_area_px):
        s_vis   = 1/(1+np.exp(-3.0*(n_visible/self.n_total - 0.5)))
        s_repr  = np.exp(-1.5 * mean_reproj)
        s_angle = np.exp(-1.0 * (mean_angle/90.0)**2)
        s_area  = np.tanh(2.0 * mean_area_px / self.ref_area)
        return float(np.clip(s_vis*s_repr*s_angle*s_area, 1e-6, 1.0))


# ── Helpers ─────────────────────────────────────────────────────────────────

def _area_px(corners_px):
    pts = corners_px.reshape(4,2)
    x,y = pts[:,0], pts[:,1]
    return 0.5*abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))

def _viewing_angle_deg(rvec):
    R,_ = cv2.Rodrigues(rvec.reshape(3,1))
    return float(np.degrees(np.arccos(np.clip(abs(R[2,2]),0,1))))


# ── MC-AWPF ─────────────────────────────────────────────────────────────────

class MultiCameraAWPF:
    def __init__(self, rig, marker_size=0.05, reliability_model=None,
                 camera_ransac_thresh=2.5, min_cameras=1):
        self.rig             = rig
        self.marker_size     = marker_size
        self.rel_model       = reliability_model or ReliabilityModel()
        self.cam_ransac_k    = camera_ransac_thresh
        self.min_cameras     = min_cameras
        self._half = marker_size/2.0
        self._flat = np.array([[-self._half,self._half,0],
                                [self._half,self._half,0],
                                [self._half,-self._half,0],
                                [-self._half,-self._half,0]], np.float64)

    def _process_camera(self, cam_idx, corners, ids, gray, board=None):
        K,dist = self.rig.K[cam_idx], self.rig.dist[cam_idx]
        obs = CameraObservation(cam_idx=cam_idx, marker_poses=[])

        if ids is None or len(ids)==0:
            return obs

        corners_ref = refine_corners(gray, corners)
        obs.n_visible = len(ids)
        areas,angles,reprs = [],[],[]

        # Per-marker flat IPPE_SQUARE for quality scoring
        for c,mid in zip(corners_ref, ids.flatten()):
            img_pts = c.reshape(4,2).astype(np.float64)
            ok,rv,tv = cv2.solvePnP(self._flat, img_pts, K, dist,
                                     flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok: continue
            reproj = compute_reprojection_error(img_pts,rv,tv,K,dist,self.marker_size)
            areas.append(_area_px(img_pts))
            angles.append(_viewing_angle_deg(rv))
            reprs.append(reproj)
            obs.marker_poses.append(MarkerPose(int(mid),rv.ravel(),tv.ravel(),reproj,
                                                corners_px=img_pts))

        if not obs.marker_poses:
            return obs

        obs.mean_reproj    = float(np.mean(reprs))
        obs.mean_area_px   = float(np.mean(areas))
        obs.mean_angle_deg = float(np.mean(angles))

        # Global board PnP for accurate camera pose
        if board is not None:
            try:
                obj_pts_all, img_pts_all = board.matchImagePoints(corners_ref, ids)
                if obj_pts_all is not None and len(obj_pts_all) >= 4:
                    ok_g,rv_g,tv_g = cv2.solvePnP(obj_pts_all, img_pts_all, K, dist,
                                                    flags=cv2.SOLVEPNP_ITERATIVE)
                    if ok_g:
                        obs.global_rvec = rv_g.ravel()
                        obs.global_tvec = tv_g.ravel()
            except Exception:
                pass

        # Fallback: single-camera AWPF if board PnP failed
        if obs.global_rvec is None and obs.marker_poses:
            fuser = AdaptiveWeightedPoseFusion()
            fp = fuser.fuse(obs.marker_poses)
            if fp:
                obs.global_rvec = fp.rvec
                obs.global_tvec = fp.tvec

        if obs.global_rvec is not None:
            obs.world_rvec, obs.world_tvec = self.rig.pose_cam_to_world(
                cam_idx, obs.global_rvec, obs.global_tvec)
            obs.reliability = self.rel_model.score(
                obs.n_visible, obs.mean_reproj,
                obs.mean_angle_deg, obs.mean_area_px)

        return obs

    def _camera_ransac(self, observations):
        valid = [o for o in observations if o.world_tvec is not None]
        if len(valid) < 3:
            for o in valid: o.is_camera_inlier = True
            return observations
        tvecs  = np.array([o.world_tvec for o in valid])
        median = np.median(tvecs, axis=0)
        dists  = np.linalg.norm(tvecs-median, axis=1)
        mad    = np.median(np.abs(dists - np.median(dists)))
        thresh = np.median(dists) + self.cam_ransac_k*mad + 0.005
        for o,d in zip(valid,dists):
            o.is_camera_inlier = bool(d <= thresh)
        if not any(o.is_camera_inlier for o in valid):
            min(valid, key=lambda o: o.mean_reproj).is_camera_inlier = True
        return observations

    def fuse_cameras(self, observations):
        observations = self._camera_ransac(observations)
        inliers = [o for o in observations
                   if o.is_camera_inlier and o.world_tvec is not None
                   and o.reliability > 0]
        if len(inliers) < self.min_cameras:
            return None
        w = np.array([o.reliability for o in inliers], np.float64)
        w /= w.sum()
        tvecs      = np.array([o.world_tvec for o in inliers])
        tvec_fused = (w[:,None]*tvecs).sum(axis=0)
        tvec_std   = np.sqrt((w[:,None]*(tvecs-tvec_fused)**2).sum(axis=0))
        rvecs      = [o.world_rvec for o in inliers]
        rvec_fused = weighted_rotation_mean(rvecs, w)
        reproj_mean= float(np.sum(w*[o.mean_reproj for o in inliers]))
        return FusedPose(rvec_fused, tvec_fused,
                         n_markers=sum(o.n_visible for o in inliers),
                         n_inliers=len(inliers),
                         mean_reproj_err=reproj_mean,
                         tvec_std=tvec_std,
                         method="MC-AWPF")

    def estimate(self, frames, board=None):
        if len(frames) != self.rig.n_cameras:
            raise ValueError(
                f'Expected {self.rig.n_cameras} frames, got {len(frames)}')
        det_dict = board.getDictionary() if board else \
                   cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        det_params = cv2.aruco.DetectorParameters()
        observations = []
        for c,frame in enumerate(frames):
            gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
            corners,ids,_ = cv2.aruco.detectMarkers(gray,det_dict,parameters=det_params)
            obs = self._process_camera(c, corners or [], ids, gray, board)
            observations.append(obs)
        return observations, self.fuse_cameras(observations)
