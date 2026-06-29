"""tests/test_mc_awpf.py — Unit tests for mc_awpf package"""
import sys, os, json, math, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
import cv2

from mc_awpf.mc_awpf import (
    MultiCameraAWPF, CameraRig, CameraObservation, ReliabilityModel
)
from mc_awpf.mc_synthetic_scene import MultiCameraRig
from pose_fusion import FusedPose


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture(scope='module')
def rig_gen():
    return MultiCameraRig(n_cameras=3)

@pytest.fixture(scope='module')
def camera_rig(rig_gen):
    return rig_gen.rig

@pytest.fixture(scope='module')
def mc(camera_rig):
    return MultiCameraAWPF(camera_rig, marker_size=0.05)

@pytest.fixture(scope='module')
def clean_frames(rig_gen):
    gt_rv = np.array([0.05, 0.08, 0.03])
    gt_tv = np.array([0.01, -0.005, 0.45])
    frames, _ = rig_gen.render_frames(gt_rv, gt_tv, noise_std=5.0)
    return frames, gt_rv, gt_tv

@pytest.fixture(scope='module')
def bgr_clean(clean_frames):
    frames, rv, tv = clean_frames
    return [cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) for f in frames], rv, tv


# ── CameraRig ────────────────────────────────────────────────────────────────

class TestCameraRig:
    def test_n_cameras(self, camera_rig):
        assert camera_rig.n_cameras == 3

    def test_K_shapes(self, camera_rig):
        for K in camera_rig.K:
            assert K.shape == (3, 3)

    def test_dist_shapes(self, camera_rig):
        for d in camera_rig.dist:
            assert d.shape == (5,)

    def test_T_cw_shapes(self, camera_rig):
        for T in camera_rig.T_cw:
            assert T.shape == (4, 4)

    def test_cam0_is_identity(self, camera_rig):
        np.testing.assert_allclose(camera_rig.T_cw[0], np.eye(4), atol=1e-10)

    def test_pose_cam_to_world_cam0(self, camera_rig):
        rv = np.array([0.1, 0.2, 0.05])
        tv = np.array([0.01, -0.005, 0.45])
        rv_w, tv_w = camera_rig.pose_cam_to_world(0, rv, tv)
        np.testing.assert_allclose(rv_w, rv, atol=1e-8)
        np.testing.assert_allclose(tv_w, tv, atol=1e-8)

    def test_json_round_trip(self, camera_rig, tmp_path):
        p = str(tmp_path / 'rig.json')
        camera_rig.to_json(p)
        loaded = CameraRig.from_json(p)
        assert loaded.n_cameras == camera_rig.n_cameras
        np.testing.assert_allclose(loaded.K[0], camera_rig.K[0], atol=1e-10)
        np.testing.assert_allclose(loaded.T_cw[1], camera_rig.T_cw[1], atol=1e-10)

    def test_cam_to_world_invertible(self, camera_rig):
        rv = np.array([0.1, 0.0, 0.0])
        tv = np.array([0.0, 0.0, 0.5])
        for c in range(camera_rig.n_cameras):
            rv_w, tv_w = camera_rig.pose_cam_to_world(c, rv, tv)
            # re-transform back: T_cw @ world_pose = cam_pose
            R_w, _ = cv2.Rodrigues(rv_w.reshape(3,1))
            T_bw = np.eye(4); T_bw[:3,:3]=R_w; T_bw[:3,3]=tv_w
            T_bc = camera_rig.T_cw[c] @ T_bw
            tv_c2 = T_bc[:3, 3]
            np.testing.assert_allclose(tv_c2, tv, atol=1e-6)


# ── ReliabilityModel ─────────────────────────────────────────────────────────

class TestReliabilityModel:
    def test_range(self):
        m = ReliabilityModel()
        for n in range(7):
            s = m.score(n, 0.1, 10.0, 2000.0)
            assert 0.0 < s <= 1.0

    def test_more_markers_higher_score(self):
        m = ReliabilityModel(n_markers_total=6)
        s2 = m.score(2, 0.1, 10.0, 2000.0)
        s5 = m.score(5, 0.1, 10.0, 2000.0)
        assert s5 > s2

    def test_better_angle_higher_score(self):
        m = ReliabilityModel()
        s_frontal = m.score(4, 0.1, 5.0,  2000.0)
        s_grazing  = m.score(4, 0.1, 80.0, 2000.0)
        assert s_frontal > s_grazing

    def test_larger_area_higher_score(self):
        m = ReliabilityModel()
        s_close = m.score(4, 0.1, 10.0, 5000.0)
        s_far   = m.score(4, 0.1, 10.0,  500.0)
        assert s_close > s_far

    def test_higher_reproj_lower_score(self):
        m = ReliabilityModel()
        s_good = m.score(4, 0.1, 10.0, 2000.0)
        s_bad  = m.score(4, 2.0, 10.0, 2000.0)
        assert s_good > s_bad

    def test_zero_visibility_low_score(self):
        m = ReliabilityModel(n_markers_total=6)
        s = m.score(0, 0.1, 10.0, 2000.0)
        assert s < 0.20  # sigmoid floor for n=0 of 6 is ~0.14


# ── MultiCameraAWPF ──────────────────────────────────────────────────────────

class TestMCEstimate:
    def test_returns_tuple(self, mc, bgr_clean, rig_gen):
        bgr, rv, tv = bgr_clean
        obs, fused = mc.estimate(bgr, board=rig_gen.board.board)
        assert isinstance(obs, list)

    def test_n_observations_equals_n_cameras(self, mc, bgr_clean, rig_gen):
        bgr, rv, tv = bgr_clean
        obs, _ = mc.estimate(bgr, board=rig_gen.board.board)
        assert len(obs) == mc.rig.n_cameras

    def test_fused_pose_returned(self, mc, bgr_clean, rig_gen):
        bgr, rv, tv = bgr_clean
        _, fused = mc.estimate(bgr, board=rig_gen.board.board)
        assert fused is not None

    def test_fused_method_label(self, mc, bgr_clean, rig_gen):
        bgr, rv, tv = bgr_clean
        _, fused = mc.estimate(bgr, board=rig_gen.board.board)
        assert fused is not None
        assert 'MC' in fused.method or 'cam' in fused.method.lower()

    def test_tvec_shape(self, mc, bgr_clean, rig_gen):
        bgr, rv, tv = bgr_clean
        _, fused = mc.estimate(bgr, board=rig_gen.board.board)
        assert fused.tvec.shape == (3,)

    def test_rvec_shape(self, mc, bgr_clean, rig_gen):
        bgr, rv, tv = bgr_clean
        _, fused = mc.estimate(bgr, board=rig_gen.board.board)
        assert fused.rvec.shape == (3,)

    def test_translation_error_under_1cm(self, mc, bgr_clean, rig_gen):
        bgr, rv, tv = bgr_clean
        _, fused = mc.estimate(bgr, board=rig_gen.board.board)
        if fused:
            t_err = np.linalg.norm(fused.tvec - tv) * 100
            assert t_err < 1.0, f"Translation error too large: {t_err:.3f} cm"

    def test_z_positive(self, mc, bgr_clean, rig_gen):
        bgr, rv, tv = bgr_clean
        _, fused = mc.estimate(bgr, board=rig_gen.board.board)
        if fused:
            assert fused.tvec[2] > 0.0

    def test_wrong_frame_count_raises(self, mc, bgr_clean, rig_gen):
        bgr, rv, tv = bgr_clean
        with pytest.raises(ValueError):
            mc.estimate(bgr[:1], board=rig_gen.board.board)

    def test_blank_frames_no_crash(self, mc, rig_gen):
        blank = [np.zeros((640, 640, 3), dtype=np.uint8)] * mc.rig.n_cameras
        obs, fused = mc.estimate(blank, board=rig_gen.board.board)
        assert isinstance(obs, list)


class TestCameraRANSAC:
    def test_inlier_flag_set(self, mc, bgr_clean, rig_gen):
        bgr, rv, tv = bgr_clean
        obs, _ = mc.estimate(bgr, board=rig_gen.board.board)
        for o in obs:
            assert hasattr(o, 'is_camera_inlier')

    def test_at_least_one_inlier(self, mc, bgr_clean, rig_gen):
        bgr, rv, tv = bgr_clean
        obs, _ = mc.estimate(bgr, board=rig_gen.board.board)
        valid = [o for o in obs if o.world_tvec is not None]
        if len(valid) >= 1:
            assert any(o.is_camera_inlier for o in valid)

    def test_outlier_camera_downweighted(self, rig_gen):
        """A camera with a wildly wrong pose should be rejected."""
        mc2 = MultiCameraAWPF(rig_gen.rig, marker_size=0.05)
        # Build 3 fake observations: 2 good, 1 very bad
        from mc_awpf.mc_awpf import CameraObservation
        obs = []
        for c in range(3):
            o = CameraObservation(cam_idx=c, marker_poses=[])
            o.world_tvec  = np.array([0.01, -0.005, 0.45])
            o.world_rvec  = np.zeros(3)
            o.global_tvec = np.array([0.01, -0.005, 0.45])
            o.reliability = 0.7
            o.n_visible   = 4
            o.mean_reproj = 0.1
            obs.append(o)
        # Outlier
        obs[2].world_tvec = np.array([5.0, 5.0, 5.0])
        mc2._camera_ransac(obs)
        assert not obs[2].is_camera_inlier


class TestMCVsEPB:
    def test_mc_not_worse_than_epb_on_clean(self, mc, rig_gen):
        """MC-AWPF should match or beat EPB on clean scenes."""
        rng = np.random.default_rng(42)
        mc_errs, epb_errs = [], []
        for _ in range(10):
            rv = np.array([0.05, 0.08, 0.03]) + rng.normal(0, 0.02, 3)
            tv = np.array([0.01, -0.005, 0.45]) + rng.normal(0, 0.005, 3)
            frames, _ = rig_gen.render_frames(rv, tv, noise_std=8.0)
            bgr = [cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) for f in frames]
            _, fused = mc.estimate(bgr, board=rig_gen.board.board)
            if fused:
                mc_errs.append(np.linalg.norm(fused.tvec - tv) * 100)
            # EPB on cam0
            gray = frames[0]
            c0, ids0, _ = cv2.aruco.detectMarkers(gray, rig_gen.board.aruco_dict,
                                                   parameters=rig_gen.board.params)
            if ids0 is not None and len(ids0) >= 2:
                from utils import refine_corners
                c0r = refine_corners(gray, c0)
                op, ip = rig_gen.board.board.matchImagePoints(c0r, ids0)
                if op is not None and len(op) >= 4:
                    ok, rv2, tv2 = cv2.solvePnP(op, ip, rig_gen.rig.K[0],
                                                  rig_gen.rig.dist[0])
                    if ok:
                        epb_errs.append(np.linalg.norm(tv2.ravel() - tv) * 100)
        if mc_errs and epb_errs:
            assert np.mean(mc_errs) <= np.mean(epb_errs) + 0.05  # within 0.05cm
