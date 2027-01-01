"""Exercise frame acquisition and inference without camera hardware or model downloads."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from perception.aruco import DetectorConfig, MarkerDetector, describe_pose
from camera_init import read_frame
from perception.types import Detection, Frame, MarkerObservation
from realsense_init import get_bounding_box_distance, read_realsense_frame

# --- Acquisition and depth ---

class AcquisitionTests(unittest.TestCase):
    def test_color_capture(self):
        # simulate a successful capture followed by a failed read
        camera = Mock()
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        camera.read.side_effect = [(True, image), (False, None)]

        with patch('camera_init.time.monotonic', return_value=12.25):
            frame = read_frame(camera)
        self.assertIs(frame.bgr, image)
        self.assertEqual(frame.timestamp, 12.25)
        self.assertIsNone(frame.depth)
        with self.assertRaises(RuntimeError):
            read_frame(camera)

    def test_realsense_units_alignment_and_buffer_lifetime(self):
        # provide known depth units, timestamps and calibration without camera hardware
        pipeline, alignment = Mock(), Mock()
        frames = alignment.process.return_value
        color = frames.get_color_frame.return_value
        depth = frames.get_depth_frame.return_value
        color.get_data.return_value = np.ones((2, 3, 3), dtype=np.uint8)
        color.get_timestamp.return_value = 1250
        color.profile.as_video_stream_profile.return_value.get_intrinsics.return_value = SimpleNamespace(
            fx=600, fy=610, ppx=1, ppy=0.5, coeffs=[0.01, 0, 0, 0, 0],
        )
        depth.get_data.return_value = np.array([[0, 1000, 1000], [1000, 1000, 5000]], dtype=np.uint16)
        depth.get_units.return_value = 0.001

        # check that alignment runs before the frame metadata is converted
        frame = read_realsense_frame(pipeline, alignment, timeout_ms=500)
        pipeline.wait_for_frames.assert_called_once_with(500)
        alignment.process.assert_called_once_with(pipeline.wait_for_frames.return_value)
        self.assertEqual(frame.timestamp, 1.25)
        np.testing.assert_array_equal(frame.camera_matrix, [[600, 0, 1], [0, 610, 0.5], [0, 0, 1]])
        np.testing.assert_array_equal(frame.dist_coeffs, [0.01, 0, 0, 0, 0])

        # Simulate the SDK reusing both buffers after capture.
        color.get_data.return_value.fill(0)
        depth.get_data.return_value.fill(0)
        self.assertTrue(frame.bgr.all())
        self.assertEqual(get_bounding_box_distance(frame, (0, 0, 3, 2)), 1.0)

        # restrict the distance measurement to one foreground pixel
        mask = np.zeros((2, 3), dtype=bool)
        mask[1, 2] = True
        self.assertEqual(get_bounding_box_distance(frame, (1, 0, 3, 2), mask), 5.0)
        with self.assertRaises(RuntimeError):
            get_bounding_box_distance(frame, (0, 0, 2, 2), mask)

    def test_color_intrinsics_survive_missing_depth(self):
        # simulate a color frame arriving without its paired depth image
        pipeline = Mock()
        frames = pipeline.wait_for_frames.return_value
        frames.get_depth_frame.return_value = None
        color = frames.get_color_frame.return_value
        color.get_timestamp.return_value = 500
        color.get_data.return_value = np.zeros((2, 3, 3), dtype=np.uint8)
        color.profile.as_video_stream_profile.return_value.get_intrinsics.return_value = SimpleNamespace(
            fx=600, fy=610, ppx=1, ppy=0.5, coeffs=[0] * 5,
        )

        frame = read_realsense_frame(pipeline)
        self.assertEqual(frame.camera_matrix[0, 0], 600)
        self.assertIsNone(frame.depth)
        self.assertIsNone(frame.depth_scale)
        self.assertFalse(frame.aligned)

    def test_unusable_depth(self):
        frame = Frame(np.zeros((2, 3, 3), dtype=np.uint8), 0.0)
        box = (0, 0, 3, 2)
        with self.assertRaises(ValueError):
            get_bounding_box_distance(frame, box)

        # Identical dimensions do not establish registration.
        frame.depth = np.ones((2, 3), dtype=np.uint16)
        frame.depth_scale = 0.001
        with self.assertRaises(ValueError):
            get_bounding_box_distance(frame, box)

        # alignment alone cannot convert raw sensor units to meters
        frame.aligned = True
        frame.depth_scale = None
        with self.assertRaises(ValueError):
            get_bounding_box_distance(frame, box)

# --- Headless observations ---

class DetectorTests(unittest.TestCase):
    def test_camera_axes(self):
        # a marker above the camera has negative y and positive elevation
        marker = describe_pose(3, np.array([1, -1, 1]))
        self.assertIsInstance(marker, MarkerObservation)
        self.assertAlmostEqual(marker.distance, 3 ** 0.5)
        self.assertAlmostEqual(marker.bearing, 45)
        self.assertAlmostEqual(marker.elevation, 45)

    def test_marker_uses_frame_calibration(self):
        # A 100-pixel span at f=500 px and side length 0.02 m implies Z=0.1 m.
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        image = np.full((240, 320, 3), 255, dtype=np.uint8)
        image[70:171, 110:211] = cv2.aruco.generateImageMarker(dictionary, 3, 101)[:, :, None]
        matrix = np.array([[500., 0, 160], [0, 500., 120], [0, 0, 1]])
        frame = Frame(image.copy(), 0.0, camera_matrix=matrix)

        # use the supplied calibration to recover the synthetic marker distance
        detector = MarkerDetector(DetectorConfig(calibration_file='unused.npz'))
        with patch('cv2.imshow', side_effect=AssertionError('Unexpected preview')):
            marker, = detector.detect(frame)
        self.assertEqual(marker.marker_id, 3)
        self.assertAlmostEqual(marker.z, 0.1, delta=0.001)
        np.testing.assert_array_equal(frame.bgr, image)

    @unittest.skipUnless(find_spec('ultralytics'), 'Requires requirements/yolo.txt')
    @patch('object_detection_camera.YOLO')
    def test_yolo_uses_color_pixels(self, model):
        from object_detection_camera import ObjectDetector

        # supply fractional box edges to check outward rounding during conversion
        result = Mock()
        result.names = {0: 'Hammer'}
        result.boxes.cpu.return_value.numpy.return_value = SimpleNamespace(
            xyxy=np.array([[1.2, 2.9, 7.1, 8.0]]), cls=[0], conf=[0.75],
        )
        model.return_value.predict.return_value = [result]
        frame = Frame(np.zeros((10, 10, 3), dtype=np.uint8), 0.0)

        objects = ObjectDetector('unused.pt').detect(frame)
        self.assertIs(model.return_value.predict.call_args.kwargs['source'], frame.bgr)
        self.assertEqual(objects, [Detection(0, 'Hammer', 0.75, (1, 2, 8, 8))])
        result.plot.assert_not_called()
