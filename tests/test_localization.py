'''Verify axial depth in meters on small, independently checkable pixel grids.'''

import unittest

import numpy as np

from perception.localization import clip_bounding_box, get_bounding_box_distance, localize_detections
from perception.types import Detection, Frame, LocalizedDetection
from scripts.benchmark_depth import generate_boxes, verify_results

class LocalizationTests(unittest.TestCase):
    def setUp(self):
        # a nonstandard scale catches code that assumes millimeters
        self.frame = Frame(
            bgr=np.zeros((2, 4, 3), np.uint8),
            timestamp=1.0,
            depth=np.array([[0, 100, 300, 0], [0, 500, 900, 65535]], dtype=np.uint16),
            depth_scale=.002,
            aligned=True,
        )
        self.box = (0, 0, 4, 2)

    def test_clipping(self):
        self.assertEqual(clip_bounding_box((-2, 1, 8, 3), self.frame.bgr.shape), (0, 1, 4, 2))
        for box in [(4, 0, 6, 1), (0, 0, 0, 1), (3, 1, 2, 2), (-4, 0, -1, 2)]:
            with self.subTest(box=box):
                self.assertIsNone(get_bounding_box_distance(self.frame, box))

    def test_median_and_scale(self):
        # the five positive pixels have median 500, the top row averages 100 and 300
        self.assertEqual(get_bounding_box_distance(self.frame, self.box), 1.)
        self.assertAlmostEqual(get_bounding_box_distance(self.frame, (-2, 0, 4, 1)), .4)
        self.assertAlmostEqual(get_bounding_box_distance(self.frame, (3, 1, 4, 2)), 131.07)

    def test_foreground_mask(self):
        mask = np.zeros((2, 4), np.uint8)
        mask[1, 2] = 255
        self.assertAlmostEqual(get_bounding_box_distance(self.frame, (1, 1, 4, 2), mask), 1.8)
        self.assertIsNone(get_bounding_box_distance(self.frame, (0, 0, 4, 1), mask))
        with self.assertRaises(ValueError):
            get_bounding_box_distance(self.frame, self.box, mask.T)

    def test_preserve_order_and_missing_depth(self):
        # the first box contains only zero depth, the second contains usable pixels
        a = Detection(0, 'tool', .8, (0, 0, 1, 2))
        b = Detection(1, 'key', .7, self.box)
        self.assertEqual(localize_detections(self.frame, []), [])
        self.assertEqual(localize_detections(self.frame, [a, b]), [
            LocalizedDetection(a, None), LocalizedDetection(b, 1.),
        ])
        rgb = Frame(self.frame.bgr, 2.)
        self.assertEqual(localize_detections(rgb, [b]), [LocalizedDetection(b, None)])

    def test_reject_invalid_calibration(self):
        # configuration failures must propagate through the batch interface
        detections = [Detection(0, 'tool', .9, self.box)]
        for scale in [None, 0, -1, np.nan, np.inf]:
            self.frame.depth_scale = scale
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                localize_detections(self.frame, detections)

        self.frame.depth_scale = .002
        self.frame.aligned = False
        with self.assertRaises(ValueError):
            localize_detections(self.frame, detections)
        self.frame.aligned = True
        self.frame.depth = self.frame.depth.T
        with self.assertRaises(ValueError):
            localize_detections(self.frame, detections)

    def test_reference_agreement(self):
        # include clipped, empty and invalid regions alongside the complete image
        verify_results(self.frame, [self.box, (-2, 0, 4, 1), (0, 0, 1, 2), (5, 0, 6, 1)])
        self.frame.depth.fill(1234)
        self.assertAlmostEqual(get_bounding_box_distance(self.frame, self.box), 2.468)

    def test_benchmark_inputs(self):
        boxes = generate_boxes((480, 640), 100)
        self.assertEqual(boxes, generate_boxes((480, 640), 100))
        self.assertEqual(len(set(boxes)), 100)
        for box in boxes:
            self.assertEqual(clip_bounding_box(box, (480, 640)), box)
