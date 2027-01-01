'''Synthetic checks for the recorded depth-to-color projection.'''

import unittest

import numpy as np

from extract_db3_frames import register_depth
from scripts.check_registration import depth_edges, measure

class RegistrationTests(unittest.TestCase):
    def setUp(self):
        # place the principal point at the center of a small synthetic image
        self.profile = {
            'width': 9,
            'height': 5,
            'camera_matrix': [100, 0, 4, 0, 100, 2, 0, 0, 1],
            'distortion_coefficients': [0] * 5,
        }
        self.transform = np.eye(4)
        self.depth = np.zeros((5, 9), np.uint16)

    def project(self):
        return register_depth(self.depth, self.profile, self.profile, 0.001, self.transform)

    def expect_point(self, x, y, value):
        # check the entire output so extra projected pixels also fail the test
        expected = np.zeros_like(self.depth)
        expected[y, x] = value
        np.testing.assert_array_equal(self.project(), expected, strict=True)

    # --- Hand-computed projections ---

    def test_identity(self):
        self.depth[1, 2:5] = [1, 1000, 65535]
        np.testing.assert_array_equal(self.project(), self.depth, strict=True)

    def test_invalid_stays_invalid(self):
        # moving the camera must not turn missing depth into a surface
        self.transform[2, 3] = 0.1
        self.assertFalse(self.project().any())

    def test_shift(self):
        # a two-centimeter translation at one meter shifts the point two columns
        self.transform[0, 3] = 0.02
        self.depth[2, 4] = 1000
        self.expect_point(6, 2, 1000)

    def test_collision(self):
        # 100 px * 0.02 m / Z shifts these by two and one pixels.
        self.transform[0, 3] = 0.02
        self.depth[2, 4:6] = [1000, 2000]
        self.expect_point(6, 2, 1000)

    def test_rotation(self):
        # rotate a point right of center onto the row below the principal point
        self.transform[:2, :2] = [[0, -1], [1, 0]]
        self.depth[2, 5] = 1000
        self.expect_point(4, 3, 1000)

    def test_color_z(self):
        # store the transformed color depth in the original millimeter units
        self.transform[2, 3] = 0.1
        self.depth[2, 4] = 1000
        self.expect_point(4, 2, 1100)

    def test_clipping(self):
        # move the last column beyond the output grid and check for wraparound
        self.transform[0, 3] = 0.02
        self.depth[2, 8] = 1000
        self.assertFalse(self.project().any())

    def test_distortion_requires_correction(self):
        self.profile['distortion_coefficients'][0] = 0.1
        with self.assertRaisesRegex(ValueError, 'undistorted'):
            self.project()

    # --- Boundary diagnostics ---

    def test_edges_ignore_holes(self):
        # check horizontal and vertical steps while ignoring missing neighbors
        z = np.array([[0, 1, 2], [1, 1, 0], [2, 1, 1]], float)
        expected = [[False, True, False], [True, False, False], [False, True, False]]
        np.testing.assert_array_equal(depth_edges(z, 0.5), expected)

    def test_crossing_uncertainty(self):
        # bracket a short gap and reject a wider region with no valid samples
        z = np.ones((1, 65))
        z[0, :30] = 2
        z[0, 30:34] = 0
        self.assertEqual(measure(z, 32, 0, 1.5), (-3, 2))
        z[0, 20:45] = 0
        self.assertIsNone(measure(z, 32, 0, 1.5))
