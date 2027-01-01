"""Check shared perception types without loading camera drivers or model weights."""

import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from perception.types import Detection, Frame, MarkerObservation

# --- Sensor inputs ---

class FrameTests(unittest.TestCase):
    def test_color_only_defaults(self):
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        frame = Frame(bgr=image, timestamp=1.25)

        # verify the default frame carries no depth or calibration assumptions
        self.assertIs(frame.bgr, image)
        self.assertEqual(frame.timestamp, 1.25)
        self.assertIsNone(frame.depth)
        self.assertIsNone(frame.depth_scale)
        self.assertIsNone(frame.camera_matrix)
        self.assertIsNone(frame.dist_coeffs)
        self.assertFalse(frame.aligned)

    def test_aligned_depth_and_calibration(self):
        # construct a color-aligned depth frame with known sensor units
        depth = np.array([[0, 500, 750], [800, 900, 1250]], dtype=np.uint16)
        matrix = np.array([[600, 0, 1], [0, 610, 0.5], [0, 0, 1]])
        distortion = np.array([0.01, -0.02, 0, 0, 0])
        frame = Frame(
            bgr=np.zeros((2, 3, 3), dtype=np.uint8),
            timestamp=2.5,
            depth=depth,
            camera_matrix=matrix,
            dist_coeffs=distortion,
            depth_scale=0.001,
            aligned=True,
        )

        # Color pixel (x=2, y=1) corresponds to 1.25 m on the aligned grid.
        self.assertTrue(frame.aligned)
        self.assertEqual(frame.depth.shape, frame.bgr.shape[:2])
        self.assertAlmostEqual(frame.depth[1, 2] * frame.depth_scale, 1.25)
        np.testing.assert_array_equal(frame.camera_matrix, matrix)
        np.testing.assert_array_equal(frame.dist_coeffs, distortion)

# --- Detector outputs ---

class ObservationTests(unittest.TestCase):
    def test_detection_fields_and_immutability(self):
        # ObjectDetector constructs these positionally, so field order matters.
        obj = Detection(0, 'Orange Hammer', 0.93, (10, 20, 50, 60))

        self.assertEqual(obj.class_id, 0)
        self.assertEqual(obj.label, 'Orange Hammer')
        self.assertEqual(obj.confidence, 0.93)
        self.assertEqual(obj.bounding_box, (10, 20, 50, 60))

        # prevent consumers from changing a shared prediction after detection
        with self.assertRaises(FrozenInstanceError):
            obj.confidence = 0.5

    def test_marker_fields_and_immutability(self):
        marker = MarkerObservation(7, 0.3, 0.0, 0.4, 0.5, 36.87, 0.0)

        # check the camera coordinates and angles exposed to downstream consumers
        self.assertEqual(marker.marker_id, 7)
        self.assertEqual((marker.x, marker.y, marker.z), (0.3, 0.0, 0.4))
        self.assertEqual(marker.distance, 0.5)
        self.assertEqual((marker.bearing, marker.elevation), (36.87, 0.0))
        with self.assertRaises(FrozenInstanceError):
            marker.marker_id = 8
