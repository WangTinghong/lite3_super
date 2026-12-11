"""验证 Lite3 深度图的坐标、栅格遮挡和失效回退。"""

import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "quadruped_lab"))

from src.tasks.locomotion.go2_supermimic.mdp.depth_elevation import prepare_policy_map, project_depth


def optical_pose(pitch, xyz):
    """相机朝机身前下方，水平像素轴向右。"""
    cos_pitch, sin_pitch = math.cos(pitch), math.sin(pitch)
    pose = np.eye(4)
    pose[:3, :3] = np.array([[0.0, -sin_pitch, cos_pitch], [-1.0, 0.0, 0.0], [0.0, -cos_pitch, -sin_pitch]])
    pose[:3, 3] = xyz
    return pose


class TestDepthElevation(unittest.TestCase):
    def test_tilted_camera_projects_level_floor_in_base_yaw_frame(self):
        rows, cols = np.indices((13, 19))
        intrinsics = np.array([[16.0, 0.0, 9.0], [0.0, 16.0, 6.0], [0.0, 0.0, 1.0]])
        base = np.array([0.0, 0.0, 0.35])
        pose = optical_pose(math.pi / 3.0, (0.12, 0.0, 0.53))
        rays = np.stack(((cols - 9.0) / 16.0, (rows - 6.0) / 16.0, np.ones_like(rows)), axis=-1)
        depth = -pose[2, 3] / (rays @ pose[2, :3])
        elevation, seen = project_depth(depth, intrinsics, pose, base, 0.0)
        self.assertEqual(elevation.shape, (31, 16))
        self.assertGreater(seen.sum(), 50)
        np.testing.assert_allclose(elevation[seen], 0.35, atol=1e-6)
        self.assertTrue(np.isnan(elevation[~seen]).all())

        frame_change = np.array([
            [0.0, -1.0, 0.0, 1.2],
            [1.0, 0.0, 0.0, -1.5],
            [0.0, 0.0, 1.0, 0.4],
            [0.0, 0.0, 0.0, 1.0],
        ])
        base_world = frame_change[:3, :3] @ base + frame_change[:3, 3]
        transformed, transformed_seen = project_depth(
            depth, intrinsics, frame_change @ pose, base_world, math.pi / 2.0,
        )
        np.testing.assert_array_equal(transformed_seen, seen)
        np.testing.assert_allclose(transformed, elevation, atol=1e-6, equal_nan=True)

    def test_highest_observation_wins_and_moved_base_changes_depth_coordinates(self):
        depth = [[0.60, 0.80, np.nan, 0.0, np.inf, -1.0, 3.01, 0.03]]
        pose = optical_pose(math.pi / 2.0, (0.0, 0.02, 0.80))
        elevation, seen = project_depth(depth, (1000.0, 1000.0, 0.0, 0.0), pose, (0.0, 0.0, 0.35), 0.0)
        self.assertEqual(seen.sum(), 1)
        self.assertTrue(seen[9, 8])
        self.assertAlmostEqual(float(elevation[9, 8]), 0.15, places=6)

        shifted, shifted_seen = project_depth(
            depth, (1000.0, 1000.0, 0.0, 0.0), pose, (0.04, 0.0, 0.38), 0.0,
        )
        self.assertEqual(shifted_seen.sum(), 1)
        self.assertTrue(shifted_seen[8, 8])
        self.assertAlmostEqual(float(shifted[8, 8]), 0.18, places=6)

    def test_policy_map_requires_coverage_and_recent_timestamp(self):
        raster = [[0.15, np.nan], [0.27, 0.99]]
        observed = [[True, True], [True, False]]
        policy_map, valid = prepare_policy_map(raster, observed, age_s=0.20, min_coverage=0.50)
        self.assertEqual(valid, 1.0)
        self.assertEqual(policy_map.dtype, np.float32)
        np.testing.assert_allclose(policy_map, [[0.15, 0.30], [0.27, 0.30]])
        for age, coverage in ((0.201, 0.50), (-0.01, 0.50), (np.nan, 0.50), (0.0, 0.51)):
            with self.subTest(age=age, coverage=coverage):
                policy_map, valid = prepare_policy_map(raster, observed, age_s=age, min_coverage=coverage)
                self.assertEqual(valid, 0.0)
                np.testing.assert_allclose(policy_map, 0.30)

    def test_rejects_invalid_calibration(self):
        pose = np.eye(4)
        pose[0, 0] = -1.0
        with self.assertRaisesRegex(ValueError, "proper rotation"):
            project_depth([[1.0]], (2.0, 2.0, 0.0, 0.0), pose, (0.0, 0.0, 0.3), 0.0)
        with self.assertRaisesRegex(ValueError, "positive focal"):
            project_depth([[1.0]], (-2.0, 2.0, 0.0, 0.0), np.eye(4), (0.0, 0.0, 0.3), 0.0)


if __name__ == "__main__":
    unittest.main()
