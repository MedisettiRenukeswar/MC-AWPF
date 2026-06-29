"""
mc_awpf/mc_synthetic_scene.py
==============================
Generates synchronized multi-camera synthetic scenes for MC-AWPF evaluation.

The rig is parameterised as N cameras arranged around a board, each with its
own intrinsics and extrinsic offset from camera-0 (world frame).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from synthetic_scene import SyntheticBoard
from mc_awpf.mc_awpf import CameraRig


class MultiCameraRig:
    """Synthetic multi-camera rig sharing one board.

    Parameters
    ----------
    n_cameras    : Number of cameras (2 or 3 supported for experiments).
    board        : SyntheticBoard instance (shared geometry).
    baseline_m   : Distance between cameras 0 and 1 (metres).
    """

    def __init__(self,
                 n_cameras  : int  = 3,
                 board      : Optional[SyntheticBoard] = None,
                 baseline_m : float = 0.15):
        self.n_cameras  = n_cameras
        self.board      = board or SyntheticBoard()
        self.baseline_m = baseline_m

        # Camera 0 = world reference (placed straight-on)
        # Camera 1 = offset +baseline_m to the right, slight inward rotation
        # Camera 2 = offset -baseline_m to the left, slight inward rotation
        self._build_rig()

    def _build_rig(self):
        b = self.baseline_m
        K0 = self.board.K.copy()

        # Slightly different intrinsics per camera (realistic)
        Ks = [
            K0,
            K0 * np.array([[1.02, 1, 1.01], [1, 1.02, 0.99], [1, 1, 1]]),
            K0 * np.array([[0.98, 1, 0.99], [1, 0.98, 1.01], [1, 1, 1]]),
        ][:self.n_cameras]
        dists = [np.zeros(5)] * self.n_cameras

        # T_cw: world → camera (camera = world for cam0)
        # cam1: translate +b along X, rotate -10° about Y (looking slightly left)
        # cam2: translate -b along X, rotate +10° about Y (looking slightly right)
        T_cws = [np.eye(4)]

        for i in range(1, self.n_cameras):
            angle = (-1) ** i * np.radians(8 * i)
            Ry = np.array([
                [ np.cos(angle), 0, np.sin(angle)],
                [             0, 1,             0],
                [-np.sin(angle), 0, np.cos(angle)],
            ])
            t  = np.array([(-1)**i * b * i * 0.7, 0.0, 0.0])
            T  = np.eye(4)
            T[:3, :3] = Ry
            T[:3,  3] = -Ry @ t   # t expressed in camera frame
            T_cws.append(T)

        labels = [f'cam{i}' for i in range(self.n_cameras)]
        self.rig = CameraRig(self.n_cameras, Ks, dists, T_cws, labels)

    def save_calibration(self, path: str):
        self.rig.to_json(path)
        print(f'[Calibration] Saved rig to {path}')

    def render_frames(self,
                      gt_rvec       : np.ndarray,
                      gt_tvec       : np.ndarray,
                      blur_sigma    : float = 0.0,
                      noise_std     : float = 0.0,
                      occlude_ids   : tuple = (),
                      per_cam_noise : Optional[List[float]] = None
                      ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Render one frame per camera at the given board pose.

        Parameters
        ----------
        gt_rvec, gt_tvec : Ground-truth board pose in world (camera-0) frame.
        blur_sigma       : Shared blur (applied to all cameras).
        noise_std        : Shared noise level.
        occlude_ids      : Marker IDs occluded in ALL cameras.
        per_cam_noise    : Per-camera additional noise [n0, n1, n2, ...].

        Returns
        -------
        (frames, gt_tvec_per_cam)
          frames[c]           : Grayscale rendered frame for camera c.
          gt_tvec_per_cam[c]  : Ground-truth tvec in camera-c frame.
        """
        frames       = []
        gt_tvecs_cam = []

        for c in range(self.n_cameras):
            T_cw = self.rig.T_cw[c]
            K_c  = self.rig.K[c]
            dist_c = self.rig.dist[c]

            # Transform board pose from world → camera c
            R_w, _ = cv2.Rodrigues(np.asarray(gt_rvec, np.float64).reshape(3, 1))
            T_board_w = np.eye(4)
            T_board_w[:3, :3] = R_w
            T_board_w[:3,  3] = np.asarray(gt_tvec, np.float64).ravel()

            T_board_c = T_cw @ T_board_w
            R_c_mat   = T_board_c[:3, :3]
            t_c       = T_board_c[:3,  3]
            rvec_c, _ = cv2.Rodrigues(R_c_mat)

            gt_tvecs_cam.append(t_c.copy())

            # Use a per-camera board renderer with correct K
            cam_board = SyntheticBoard(
                cols=self.board.cols,
                rows=self.board.rows,
                marker_size=self.board.marker_size,
                marker_sep=self.board.marker_sep,
                frame_w=self.board.frame_w,
                frame_h=self.board.frame_h,
                K=K_c,
                dist=dist_c,
            )

            cam_noise = noise_std
            if per_cam_noise is not None and c < len(per_cam_noise):
                cam_noise = max(noise_std, per_cam_noise[c])

            frame = cam_board.render(
                rvec_c.ravel(), t_c,
                blur_sigma  = blur_sigma,
                noise_std   = cam_noise,
                occlude_ids = occlude_ids,
            )
            frames.append(frame)

        return frames, gt_tvecs_cam
