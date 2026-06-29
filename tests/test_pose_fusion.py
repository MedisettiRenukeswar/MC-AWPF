"""tests/test_pose_fusion.py — Unit tests for pose_fusion.py"""
import math, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
import cv2
from pose_fusion import (
    AdaptiveWeightedPoseFusion, MarkerPose, FusedPose,
    weighted_rotation_mean, _log_SO3, _exp_so3
)

@pytest.fixture
def good_poses():
    tv = np.array([0.1, 0.2, 0.5])
    return [MarkerPose(i, np.zeros(3), tv + np.random.RandomState(i).normal(0,0.001,3), 0.1+i*0.05)
            for i in range(4)]

class TestWeights:
    def test_sum_to_one(self, good_poses):
        f = AdaptiveWeightedPoseFusion()
        w = f.compute_weights(good_poses)
        assert abs(w.sum() - 1.0) < 1e-10

    def test_lower_error_gets_higher_weight(self):
        p_good = MarkerPose(0, np.zeros(3), np.zeros(3), 0.1)
        p_bad  = MarkerPose(1, np.zeros(3), np.zeros(3), 2.0)
        f = AdaptiveWeightedPoseFusion()
        w = f.compute_weights([p_good, p_bad])
        assert w[0] > w[1]

    def test_nonnegative(self, good_poses):
        w = AdaptiveWeightedPoseFusion().compute_weights(good_poses)
        assert (w >= 0).all()

class TestRotationMean:
    def test_single_rotation(self):
        rv = np.array([0.3, -0.2, 0.1])
        result = weighted_rotation_mean([rv], np.array([1.0]))
        np.testing.assert_allclose(result, rv, atol=1e-9)

    def test_identity_mean(self):
        result = weighted_rotation_mean([np.zeros(3)]*4, np.ones(4)/4)
        assert np.linalg.norm(result) < 1e-9

    def test_symmetric_mean(self):
        rv1 = np.array([0.1, 0.0, 0.0])
        rv2 = np.array([-0.1, 0.0, 0.0])
        result = weighted_rotation_mean([rv1, rv2], np.array([0.5, 0.5]))
        assert np.linalg.norm(result) < 1e-6

class TestOutlierRejection:
    def test_extreme_outlier_rejected(self):
        poses = [MarkerPose(i, np.zeros(3), np.array([0.1,0.2,0.5]), 0.1) for i in range(4)]
        poses.append(MarkerPose(99, np.zeros(3), np.array([50.,50.,50.]), 0.1))
        f = AdaptiveWeightedPoseFusion(use_outlier_reject=True)
        result = f.ransac_reject(poses)
        assert not result[-1].inlier

    def test_all_inlier_when_consistent(self):
        poses = [MarkerPose(i, np.zeros(3), np.array([0.1,0.2,0.5])+np.random.RandomState(i).normal(0,0.001,3), 0.1)
                 for i in range(5)]
        f = AdaptiveWeightedPoseFusion()
        result = f.ransac_reject(poses)
        assert all(p.inlier for p in result)

class TestFusion:
    def test_returns_fused_pose(self, good_poses):
        f = AdaptiveWeightedPoseFusion()
        result = f.fuse(good_poses)
        assert isinstance(result, FusedPose)

    def test_empty_returns_none(self):
        assert AdaptiveWeightedPoseFusion().fuse([]) is None

    def test_single_pose_returned(self):
        p = MarkerPose(0, np.zeros(3), np.array([0.3, 0.1, 0.5]), 0.5)
        r = AdaptiveWeightedPoseFusion().fuse([p])
        assert r is not None
        np.testing.assert_allclose(r.tvec, p.tvec, atol=1e-9)

    def test_identical_poses_fuse_exactly(self):
        tv = np.array([0.1, 0.2, 0.5])
        poses = [MarkerPose(i, np.zeros(3), tv.copy(), 0.1) for i in range(4)]
        fused = AdaptiveWeightedPoseFusion().fuse(poses)
        np.testing.assert_allclose(fused.tvec, tv, atol=1e-9)

    def test_fused_better_than_worst(self, good_poses):
        tv_gt = np.array([0.1, 0.2, 0.5])
        fused = AdaptiveWeightedPoseFusion().fuse(good_poses)
        worst = max(good_poses, key=lambda p: np.linalg.norm(p.tvec - tv_gt))
        err_worst  = np.linalg.norm(worst.tvec  - tv_gt)
        err_fused  = np.linalg.norm(fused.tvec  - tv_gt)
        assert err_fused <= err_worst + 1e-6

    def test_n_inliers_set(self, good_poses):
        fused = AdaptiveWeightedPoseFusion().fuse(good_poses)
        assert fused.n_inliers >= 1

    def test_tvec_std_nonnegative(self, good_poses):
        fused = AdaptiveWeightedPoseFusion().fuse(good_poses)
        assert (fused.tvec_std >= 0).all()

class TestSO3Utils:
    def test_log_exp_round_trip(self):
        rv = np.array([0.3, -0.2, 0.7])
        R  = _exp_so3(rv)
        rv2 = _log_SO3(R)
        np.testing.assert_allclose(rv, rv2, atol=1e-6)

    def test_identity_log_is_zero(self):
        log_I = _log_SO3(np.eye(3))
        assert np.linalg.norm(log_I) < 1e-10
