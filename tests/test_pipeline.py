"""
tests/test_pipeline.py
======================
Integration tests for the end-to-end pipeline:
detect_and_pose_aruco.py  ·  cam.py  ·  detect_and_pose_aruco_debug.py

All tests use the project's own aruco_sample.jpg and aruco_snap_3.jpg.
No webcam or physical setup required.
"""

import subprocess
import sys
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils import load_camera_params
from detect_and_pose_aruco import (
    get_aruco_dictionary,
    create_detector_params,
    process_frame,
)

# Paths (relative to project root — tests run from there via pytest)
SAMPLE_IMG  = "aruco_sample.jpg"
SNAP3_IMG   = "aruco_snap_3.jpg"
CAMERA_NPZ  = "outputs/camera.npz"


@pytest.fixture(scope="session", autouse=True)
def generate_camera_npz():
    """Ensure outputs/camera.npz exists before any test runs."""
    Path("outputs").mkdir(exist_ok=True)
    if not Path(CAMERA_NPZ).exists():
        subprocess.run(
            [sys.executable, "cam.py", "--width", "672", "--height", "644",
             "--out", CAMERA_NPZ],
            check=True
        )
    yield


# ===========================================================================
# cam.py
# ===========================================================================

class TestCamPy:

    def test_outputs_npz(self, tmp_path):
        out = tmp_path / "cam_test.npz"
        r = subprocess.run(
            [sys.executable, "cam.py", "--width", "640", "--height", "480",
             "--out", str(out)],
            capture_output=True
        )
        assert r.returncode == 0, r.stderr.decode()
        assert out.exists()

    def test_K_shape(self, tmp_path):
        out = tmp_path / "cam_shape.npz"
        subprocess.run([sys.executable, "cam.py", "--out", str(out)], check=True)
        K, _, _ = load_camera_params(str(out))
        assert K.shape == (3, 3)

    def test_principal_point_matches_size(self, tmp_path):
        """cx should equal width/2, cy should equal height/2."""
        out = tmp_path / "cam_pp.npz"
        W, H = 960, 540
        subprocess.run(
            [sys.executable, "cam.py", f"--width={W}", f"--height={H}",
             "--out", str(out)],
            check=True
        )
        K, _, _ = load_camera_params(str(out))
        assert abs(K[0, 2] - W / 2) < 1e-6
        assert abs(K[1, 2] - H / 2) < 1e-6

    def test_fx_equals_fy(self, tmp_path):
        out = tmp_path / "cam_fxfy.npz"
        subprocess.run([sys.executable, "cam.py", "--out", str(out)], check=True)
        K, _, _ = load_camera_params(str(out))
        assert abs(K[0, 0] - K[1, 1]) < 1e-6

    def test_dist_all_zeros(self, tmp_path):
        out = tmp_path / "cam_dist.npz"
        subprocess.run([sys.executable, "cam.py", "--out", str(out)], check=True)
        _, dist, _ = load_camera_params(str(out))
        np.testing.assert_array_equal(dist, np.zeros(5))


# ===========================================================================
# get_aruco_dictionary / create_detector_params
# ===========================================================================

class TestArucoHelpers:

    def test_valid_dict_name(self):
        d = get_aruco_dictionary("DICT_6X6_250")
        assert d is not None

    def test_invalid_dict_name_raises(self):
        with pytest.raises(SystemExit):
            get_aruco_dictionary("DICT_NONEXISTENT_99")

    def test_detector_params_type(self):
        p = create_detector_params()
        assert isinstance(p, cv2.aruco.DetectorParameters)


# ===========================================================================
# process_frame (core pipeline)
# ===========================================================================

class TestProcessFrame:

    @pytest.fixture
    def setup(self):
        K, dist, _ = load_camera_params(CAMERA_NPZ)
        d = get_aruco_dictionary("DICT_6X6_250")
        p = create_detector_params()
        return K, dist, d, p

    def test_sample_image_detected(self, setup):
        """aruco_sample.jpg must produce exactly 1 detection."""
        K, dist, d, p = setup
        img = cv2.imread(SAMPLE_IMG)
        assert img is not None, f"Cannot load {SAMPLE_IMG}"
        _, poses = process_frame(img, d, p, K, dist, 0.05)
        assert len(poses) == 1

    def test_sample_image_marker_id(self, setup):
        """The detected marker in aruco_sample.jpg should be ID=8."""
        K, dist, d, p = setup
        img = cv2.imread(SAMPLE_IMG)
        _, poses = process_frame(img, d, p, K, dist, 0.05)
        assert poses[0]["id"] == 8

    def test_snap3_detected(self, setup):
        """aruco_snap_3.jpg must produce at least 1 detection."""
        K, dist, d, p = setup
        img = cv2.imread(SNAP3_IMG)
        assert img is not None
        _, poses = process_frame(img, d, p, K, dist, 0.05)
        assert len(poses) >= 1

    def test_pose_dict_keys(self, setup):
        K, dist, d, p = setup
        img = cv2.imread(SAMPLE_IMG)
        _, poses = process_frame(img, d, p, K, dist, 0.05)
        for key in ("id", "tvec", "rvec", "reproj_err"):
            assert key in poses[0]

    def test_tvec_shape(self, setup):
        K, dist, d, p = setup
        img = cv2.imread(SAMPLE_IMG)
        _, poses = process_frame(img, d, p, K, dist, 0.05)
        assert poses[0]["tvec"].shape == (3,)

    def test_rvec_shape(self, setup):
        K, dist, d, p = setup
        img = cv2.imread(SAMPLE_IMG)
        _, poses = process_frame(img, d, p, K, dist, 0.05)
        assert poses[0]["rvec"].shape == (3,)

    def test_reproj_err_nonnegative(self, setup):
        K, dist, d, p = setup
        img = cv2.imread(SAMPLE_IMG)
        _, poses = process_frame(img, d, p, K, dist, 0.05)
        assert poses[0]["reproj_err"] >= 0.0

    def test_annotated_frame_shape(self, setup):
        K, dist, d, p = setup
        img = cv2.imread(SAMPLE_IMG)
        annotated, _ = process_frame(img, d, p, K, dist, 0.05)
        assert annotated.shape == img.shape

    def test_no_detection_on_blank(self, setup):
        K, dist, d, p = setup
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        _, poses = process_frame(blank, d, p, K, dist, 0.05)
        assert poses == []

    def test_subpix_vs_no_subpix_pose_close(self, setup):
        """With and without subpix, tvec Z should agree within 5 mm."""
        K, dist, d, p = setup
        img = cv2.imread(SAMPLE_IMG)
        _, poses_sp = process_frame(img, d, p, K, dist, 0.05, subpix=True)
        _, poses_no = process_frame(img, d, p, K, dist, 0.05, subpix=False)
        if poses_sp and poses_no:
            dz = abs(poses_sp[0]["tvec"][2] - poses_no[0]["tvec"][2])
            assert dz < 0.005, f"Z difference too large: {dz:.4f} m"

    def test_z_positive_for_frontal_marker(self, setup):
        """Z translation must be positive (marker is in front of camera)."""
        K, dist, d, p = setup
        img = cv2.imread(SAMPLE_IMG)
        _, poses = process_frame(img, d, p, K, dist, 0.05)
        assert poses[0]["tvec"][2] > 0.0

    def test_wrong_dict_gives_no_detection(self, setup):
        """Default sample uses DICT_6X6 — DICT_4X4_50 should miss it."""
        K, dist, _, p = setup
        d4 = get_aruco_dictionary("DICT_4X4_50")
        img = cv2.imread(SAMPLE_IMG)
        _, poses = process_frame(img, d4, p, K, dist, 0.05)
        assert poses == []


# ===========================================================================
# CLI integration
# ===========================================================================

class TestCLI:

    def test_image_mode_creates_output(self, tmp_path):
        out = tmp_path / "out.jpg"
        r = subprocess.run(
            [sys.executable, "detect_and_pose_aruco.py",
             "--camera-file", CAMERA_NPZ,
             "--source", SAMPLE_IMG,
             "--dict", "DICT_6X6_250",
             "--out", str(out)],
            capture_output=True
        )
        assert r.returncode == 0, r.stderr.decode()
        assert out.exists()
        assert out.stat().st_size > 1000   # non-trivial file

    def test_image_mode_with_no_subpix(self, tmp_path):
        out = tmp_path / "out_nsp.jpg"
        r = subprocess.run(
            [sys.executable, "detect_and_pose_aruco.py",
             "--camera-file", CAMERA_NPZ,
             "--source", SAMPLE_IMG,
             "--dict", "DICT_6X6_250",
             "--no-subpix",
             "--out", str(out)],
            capture_output=True
        )
        assert r.returncode == 0, r.stderr.decode()
        assert out.exists()

    def test_debug_script_creates_output(self, tmp_path):
        out = tmp_path / "debug_out.jpg"
        r = subprocess.run(
            [sys.executable, "detect_and_pose_aruco_debug.py",
             "--image", SAMPLE_IMG,
             "--camera", CAMERA_NPZ,
             "--out", str(out)],
            capture_output=True
        )
        assert r.returncode == 0, r.stderr.decode()
        assert out.exists()

    def test_cam_py_runs(self, tmp_path):
        out = tmp_path / "c.npz"
        r = subprocess.run(
            [sys.executable, "cam.py", "--out", str(out)],
            capture_output=True
        )
        assert r.returncode == 0, r.stderr.decode()

    def test_pnp_script_runs(self, tmp_path):
        out = tmp_path / "pnp.jpg"
        r = subprocess.run(
            [sys.executable, "detect_and_pose_pnp.py",
             "--camera-file", CAMERA_NPZ,
             "--image", SAMPLE_IMG,
             "--out", str(out)],
            capture_output=True
        )
        assert r.returncode == 0, r.stderr.decode()
        assert out.exists()
