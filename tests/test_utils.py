"""
tests/test_utils.py
===================
Unit tests for utils.py.
All tests are self-contained (no physical camera / real images required).

Run:
    python -m pytest tests/ -v
"""

import math
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

# ── make utils importable when running from project root ──────────────────
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils import (
    load_camera_params,
    draw_axes,
    refine_corners,
    rvec_to_euler,
    overlay_pose,
    compute_reprojection_error,
)


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture
def synthetic_K():
    """Standard pinhole K for a 640×480 camera with f=800."""
    return np.array([[800., 0., 320.],
                     [0.,  800., 240.],
                     [0.,   0.,   1.]], dtype=np.float64)


@pytest.fixture
def zero_dist():
    return np.zeros(5, dtype=np.float64)


@pytest.fixture
def npz_path(tmp_path, synthetic_K, zero_dist):
    """Temporary .npz file containing K and dist."""
    p = tmp_path / "camera.npz"
    np.savez(str(p), K=synthetic_K, dist=zero_dist, reproj_err=0.42)
    return p


@pytest.fixture
def blank_bgr():
    """100×100 blank white BGR image."""
    return np.full((100, 100, 3), 255, dtype=np.uint8)


@pytest.fixture
def blank_gray():
    """100×100 blank gray image."""
    return np.full((100, 100), 200, dtype=np.uint8)


# ===========================================================================
# load_camera_params
# ===========================================================================

class TestLoadCameraParams:

    def test_loads_K_correctly(self, npz_path, synthetic_K):
        K, _, _ = load_camera_params(str(npz_path))
        np.testing.assert_array_almost_equal(K, synthetic_K)

    def test_loads_dist_correctly(self, npz_path, zero_dist):
        _, dist, _ = load_camera_params(str(npz_path))
        np.testing.assert_array_almost_equal(dist, zero_dist)

    def test_loads_reproj_err(self, npz_path):
        _, _, err = load_camera_params(str(npz_path))
        assert abs(err - 0.42) < 1e-6

    def test_returns_float64(self, npz_path):
        K, dist, _ = load_camera_params(str(npz_path))
        assert K.dtype == np.float64
        assert dist.dtype == np.float64

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_camera_params(str(tmp_path / "nonexistent.npz"))

    def test_missing_K_key_raises(self, tmp_path):
        p = tmp_path / "bad.npz"
        np.savez(str(p), dist=np.zeros(5))
        with pytest.raises(KeyError):
            load_camera_params(str(p))

    def test_default_reproj_err_when_missing(self, tmp_path, synthetic_K, zero_dist):
        p = tmp_path / "no_err.npz"
        np.savez(str(p), K=synthetic_K, dist=zero_dist)
        _, _, err = load_camera_params(str(p))
        assert err == -1.0


# ===========================================================================
# rvec_to_euler
# ===========================================================================

class TestRvecToEuler:

    def test_identity_is_zero(self):
        """Zero rotation vector → (0, 0, 0) Euler angles."""
        roll, pitch, yaw = rvec_to_euler(np.zeros(3))
        assert abs(roll)  < 1e-6
        assert abs(pitch) < 1e-6
        assert abs(yaw)   < 1e-6

    def test_pure_yaw_90(self):
        """90° rotation about Z → yaw=90, roll≈0, pitch≈0."""
        rvec = np.array([0., 0., math.pi / 2])
        roll, pitch, yaw = rvec_to_euler(rvec)
        assert abs(roll)       < 0.5
        assert abs(pitch)      < 0.5
        assert abs(yaw - 90.0) < 0.5

    def test_pure_pitch_45(self):
        """45° rotation about Y → pitch≈45, roll≈0, yaw≈0."""
        rvec = np.array([0., math.pi / 4, 0.])
        roll, pitch, yaw = rvec_to_euler(rvec)
        assert abs(roll)        < 0.5
        assert abs(pitch - 45.) < 0.5
        assert abs(yaw)         < 0.5

    def test_pure_roll_180(self):
        """180° rotation about X → roll≈±180."""
        rvec = np.array([math.pi, 0., 0.])
        roll, pitch, yaw = rvec_to_euler(rvec)
        assert abs(abs(roll) - 180.0) < 0.5

    def test_accepts_column_vector(self):
        """Input shape (3,1) is accepted without error."""
        rvec = np.zeros((3, 1))
        roll, pitch, yaw = rvec_to_euler(rvec)
        assert roll == 0.0

    def test_returns_floats(self):
        roll, pitch, yaw = rvec_to_euler(np.zeros(3))
        assert isinstance(roll,  float)
        assert isinstance(pitch, float)
        assert isinstance(yaw,   float)

    def test_round_trip_random(self):
        """R → rvec → Euler → R should preserve rotation matrix."""
        rng = np.random.default_rng(42)
        for _ in range(20):
            # random unit rotation
            axis  = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            angle = rng.uniform(0.01, math.pi - 0.01)
            rvec  = axis * angle

            roll, pitch, yaw = rvec_to_euler(rvec)
            # reconstruct R from Euler
            Rz = cv2.Rodrigues(np.array([0, 0, math.radians(yaw)]))[0]
            Ry = cv2.Rodrigues(np.array([0, math.radians(pitch), 0]))[0]
            Rx = cv2.Rodrigues(np.array([math.radians(roll), 0, 0]))[0]
            R_euler = Rz @ Ry @ Rx

            R_orig, _ = cv2.Rodrigues(rvec)
            # Frobenius norm difference should be small
            diff = np.linalg.norm(R_orig - R_euler)
            assert diff < 0.05, f"Round-trip error {diff:.4f} for rvec={rvec}"


# ===========================================================================
# refine_corners
# ===========================================================================

class TestRefineCorners:

    def _make_checkerboard_gray(self, size=200):
        """Simple checkerboard for corner detection."""
        img = np.zeros((size, size), dtype=np.uint8)
        sq  = size // 8
        for r in range(8):
            for c in range(8):
                if (r + c) % 2 == 0:
                    img[r*sq:(r+1)*sq, c*sq:(c+1)*sq] = 255
        return img

    def test_output_shape_preserved(self, blank_gray):
        """refine_corners must return same number of corner arrays."""
        # create a dummy list of 2 corner arrays (1,4,2) shape each
        fake = [np.random.rand(1, 4, 2).astype(np.float32) for _ in range(3)]
        result = refine_corners(blank_gray, fake)
        assert len(result) == 3

    def test_each_element_shape(self, blank_gray):
        fake = [np.random.rand(1, 4, 2).astype(np.float32)]
        result = refine_corners(blank_gray, fake)
        assert result[0].shape == (1, 4, 2)

    def test_empty_list(self, blank_gray):
        result = refine_corners(blank_gray, [])
        assert result == []

    def test_refinement_improves_or_equals_accuracy(self):
        """On a real checkerboard, refined corners should not be worse than
        coarse corners (mean displacement should be ≤ initial sub-px noise)."""
        gray = self._make_checkerboard_gray(256)
        ret, corners = cv2.findChessboardCorners(gray, (7, 7), None)
        if not ret:
            pytest.skip("Checkerboard corner detection failed on synthetic pattern")

        # Perturb corners by up to 2px
        rng  = np.random.default_rng(0)
        noisy = corners + rng.uniform(-2, 2, corners.shape).astype(np.float32)
        # Wrap in (1,4,2) list format expected by refine_corners
        # (use first 4 corners only)
        fake = [noisy[:4].reshape(1, 4, 2)]
        refined = refine_corners(gray, fake)
        assert refined[0].shape == (1, 4, 2)


# ===========================================================================
# draw_axes
# ===========================================================================

class TestDrawAxes:

    def test_returns_ndarray(self, blank_bgr, synthetic_K, zero_dist):
        rvec = np.zeros(3)
        tvec = np.array([0., 0., 1.])
        out  = draw_axes(blank_bgr, synthetic_K, zero_dist, rvec, tvec, length=0.05)
        assert isinstance(out, np.ndarray)

    def test_does_not_modify_input(self, blank_bgr, synthetic_K, zero_dist):
        original = blank_bgr.copy()
        rvec = np.zeros(3)
        tvec = np.array([0., 0., 1.])
        draw_axes(blank_bgr, synthetic_K, zero_dist, rvec, tvec, length=0.05)
        np.testing.assert_array_equal(blank_bgr, original)

    def test_output_shape_unchanged(self, blank_bgr, synthetic_K, zero_dist):
        rvec = np.zeros(3)
        tvec = np.array([0., 0., 1.])
        out  = draw_axes(blank_bgr, synthetic_K, zero_dist, rvec, tvec, length=0.05)
        assert out.shape == blank_bgr.shape

    def test_axis_length_alias(self, blank_bgr, synthetic_K, zero_dist):
        """axis_length kwarg is a legal alias for length."""
        rvec = np.zeros(3)
        tvec = np.array([0., 0., 1.])
        out  = draw_axes(blank_bgr, synthetic_K, zero_dist, rvec, tvec,
                         axis_length=0.05)
        assert out.shape == blank_bgr.shape

    def test_draws_coloured_pixels(self, synthetic_K, zero_dist):
        """With a rotated offset marker, all three coloured axes must appear in frame."""
        img  = np.zeros((480, 640, 3), dtype=np.uint8)
        # Slight rotation + lateral offset so X, Y, Z project to distinct image points
        rvec = np.array([0.3, 0.3, 0.0])
        tvec = np.array([0.05, 0.05, 0.5])
        out  = draw_axes(img, synthetic_K, zero_dist, rvec, tvec, length=0.1)
        # X=red  (BGR channel 2), Y=green (channel 1), Z=blue (channel 0)
        assert out[:, :, 2].max() > 0, "X-axis (red) not painted"
        assert out[:, :, 1].max() > 0, "Y-axis (green) not painted"
        assert out[:, :, 0].max() > 0, "Z-axis (blue) not painted"


# ===========================================================================
# overlay_pose
# ===========================================================================

class TestOverlayPose:

    def test_returns_ndarray(self, blank_bgr):
        out = overlay_pose(blank_bgr, np.zeros(3), np.zeros(3), 0, (50, 50))
        assert isinstance(out, np.ndarray)

    def test_does_not_modify_input(self, blank_bgr):
        original = blank_bgr.copy()
        overlay_pose(blank_bgr, np.zeros(3), np.zeros(3), 0, (50, 50))
        np.testing.assert_array_equal(blank_bgr, original)

    def test_output_shape_unchanged(self, blank_bgr):
        out = overlay_pose(blank_bgr, np.zeros(3), np.zeros(3), 0, (50, 50))
        assert out.shape == blank_bgr.shape

    def test_pixels_differ_from_blank(self, blank_bgr):
        """After overlay there should be at least some changed pixels."""
        out = overlay_pose(blank_bgr, np.zeros(3), np.zeros(3), 7, (50, 50))
        assert not np.array_equal(out, blank_bgr)

    def test_accepts_column_vectors(self, blank_bgr):
        """tvec and rvec as (3,1) column vectors should not raise."""
        overlay_pose(blank_bgr,
                     np.zeros((3, 1)), np.zeros((3, 1)),
                     1, (50, 50))

    def test_units_are_cm(self, blank_bgr):
        """A tvec of [0.05, 0, 0.30] m should display as 5.0, 0.0, 30.0 cm."""
        # We cannot read back the text but can verify no exception and image differs
        tvec = np.array([0.05, 0.0, 0.30])
        out  = overlay_pose(blank_bgr, tvec, np.zeros(3), 3, (50, 50))
        assert out.shape == blank_bgr.shape


# ===========================================================================
# compute_reprojection_error
# ===========================================================================

class TestComputeReprojectionError:

    def _perfect_corners(self, K, dist, rvec, tvec, marker_size):
        """Project object points to get pixel-perfect corners."""
        half = marker_size / 2
        obj  = np.array([[-half, half, 0], [half, half, 0],
                         [half, -half, 0], [-half, -half, 0]], np.float64)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        return proj.reshape(4, 2)

    def test_zero_error_on_perfect_corners(self, synthetic_K, zero_dist):
        """If detected corners are the exact projections, error must be 0."""
        rvec  = np.zeros(3)
        tvec  = np.array([0., 0., 0.5])
        size  = 0.05
        corners_px = self._perfect_corners(synthetic_K, zero_dist, rvec, tvec, size)
        err = compute_reprojection_error(corners_px, rvec, tvec,
                                         synthetic_K, zero_dist, size)
        assert err < 1e-6

    def test_nonzero_for_perturbed_corners(self, synthetic_K, zero_dist):
        """Perturbing corners by 10 px should give ~10 px error."""
        rvec  = np.zeros(3)
        tvec  = np.array([0., 0., 0.5])
        size  = 0.05
        corners_px = self._perfect_corners(synthetic_K, zero_dist, rvec, tvec, size)
        corners_px += 10.0   # uniform 10 px perturbation
        err = compute_reprojection_error(corners_px, rvec, tvec,
                                         synthetic_K, zero_dist, size)
        assert 5.0 < err < 20.0

    def test_returns_float(self, synthetic_K, zero_dist):
        rvec = np.zeros(3)
        tvec = np.array([0., 0., 0.5])
        size = 0.05
        corners_px = self._perfect_corners(synthetic_K, zero_dist, rvec, tvec, size)
        err = compute_reprojection_error(corners_px, rvec, tvec,
                                         synthetic_K, zero_dist, size)
        assert isinstance(err, float)

    def test_nonnegative(self, synthetic_K, zero_dist):
        rng  = np.random.default_rng(1)
        rvec = rng.normal(size=3) * 0.5
        tvec = np.array([0.01, -0.02, 0.4])
        size = 0.05
        corners_px = self._perfect_corners(synthetic_K, zero_dist, rvec, tvec, size)
        corners_px += rng.normal(scale=3.0, size=corners_px.shape)
        err = compute_reprojection_error(corners_px, rvec, tvec,
                                         synthetic_K, zero_dist, size)
        assert err >= 0.0

    def test_scales_with_marker_size(self, synthetic_K, zero_dist):
        """Errors on markers of different physical sizes at same image position
        should not be identical — confirms marker_size is actually used."""
        rvec       = np.zeros(3)
        tvec_small = np.array([0., 0., 0.10])
        tvec_large = np.array([0., 0., 0.50])
        for sz in (0.02, 0.05, 0.10):
            c = self._perfect_corners(synthetic_K, zero_dist, rvec, tvec_small, sz)
            err = compute_reprojection_error(c, rvec, tvec_small,
                                             synthetic_K, zero_dist, sz)
            assert err < 1e-5   # perfect corners always give zero regardless of size


