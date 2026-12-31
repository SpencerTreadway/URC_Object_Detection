'''Exercise segmentation geometry and exports without loading a checkpoint.'''

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from scripts.segment_prelabels import check_prompt, choose_box, predict_masks, segment_frame
from scripts.review_prelabels import pixel_boxes

class SegmentationTests(unittest.TestCase):
    def setUp(self):
        # place the foreground against the bottom and right image edges
        self.image = np.zeros((12, 20, 3), np.uint8)
        self.mask = np.zeros((12, 20), bool)
        self.mask[3:12, 13:20] = True
        self.prompt = (12, 2, 20, 12)

    def test_prompt_order_and_size(self):
        # allow export rounding while rejecting a different rectangle or image size
        result = dict(original_width=20, original_height=12, value=dict(x=60, y=16.67, width=40, height=83.33))
        self.assertTrue(check_prompt(self.prompt, result, 20, 12))
        self.assertFalse(check_prompt((0, 0, 8, 10), result, 20, 12))
        self.assertFalse(check_prompt(self.prompt, result, 21, 12))

    def test_border_and_half_open_bounds(self):
        box, flag = choose_box(self.prompt, self.mask, 0.9, 0.75, 0.5)
        self.assertEqual(box, (13, 3, 20, 12))
        self.assertEqual(flag, 'segmented')

    def test_unreliable_masks_preserve_proposals(self):
        # verify each rejection reason preserves the original proposal
        cases = [
            (None, 0, 'missing'),
            (np.zeros_like(self.mask), 1, 'missing'),
            (self.mask, 0.2, 'low_quality'),
            (np.fliplr(self.mask), 0.9, 'disagree'),
        ]
        for mask, score, flag in cases:
            with self.subTest(flag=flag):
                self.assertEqual(choose_box(self.prompt, mask, score, 0.75, 0.5), (self.prompt, flag))

    def test_no_automatic_masks_on_empty_frames(self):
        self.assertEqual(predict_masks(None, self.image, []), {})

    def test_filtered_prompt_keeps_its_index(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for folder in ('masks', 'preview', 'yolo'):
                (output / folder).mkdir()
            args = SimpleNamespace(output=output, min_quality=0.75, min_iou=0.5)

            # simulate SAM returning only the second of two prompted masks
            prompts = [(0, 0, 5, 5), self.prompt]
            results = [dict(value={}, score=0.4), dict(value={}, score=0.8)]
            with patch('scripts.segment_prelabels.predict_masks', return_value={1: (self.mask, 0.9)}):
                rows = segment_frame(None, self.image, 'frame.png', prompts, results, args)

            # check the mask, rectangle and label still refer to the same prompt
            self.assertEqual([row[-1] for row in rows], ['missing', 'segmented'])
            self.assertEqual(results[1]['value']['x'], 65)
            self.assertEqual(results[1]['score'], 0.8)
            encoded = cv2.imread(str(output / rows[1][2]), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(encoded, self.mask.astype(np.uint8) * 255, strict=True)
            boxes = list(pixel_boxes(output / 'yolo/frame.txt', 20, 12))
            self.assertEqual(boxes, [prompts[0], (13, 3, 20, 12)])
