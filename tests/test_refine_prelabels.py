'''Single-target proposal policy, independent of the optional YOLO runtime.'''

import unittest

from perception.types import Detection
from scripts.refine_prelabels import iou, propose

class ProposalTests(unittest.TestCase):
    def setUp(self):
        # use one high-confidence target and a second box touching the image border
        self.size = (100, 100)
        self.primary = Detection(0, 'Controller', 0.9, (10, 20, 70, 80))
        self.other = Detection(0, 'Controller', 0.6, (80, 80, 100, 100))

    def test_overlap(self):
        # check half overlap and adjacent boxes with no shared pixels
        self.assertEqual(iou((0, 0, 4, 4), (0, 0, 2, 4)), 0.5)
        self.assertEqual(iou((0, 0, 4, 4), (4, 0, 8, 4)), 0)

    def test_select_highest_confidence(self):
        # reverse the detection order to verify selection by confidence
        original = [self.primary.bounding_box, self.other.bounding_box]
        boxes, flag = propose(original, [self.other, self.primary], self.size)
        self.assertEqual(boxes, [(10, 20, 70, 80, 0.9)])
        self.assertEqual(flag, 'multiple')

    def test_new_partial_target(self):
        # flag a cropped target missed by the original detector
        boxes, flag = propose([], [self.other], self.size)
        self.assertEqual(boxes, [(80, 80, 100, 100, 0.6)])
        self.assertEqual(flag, 'added+border')

    def test_absence_and_disagreement(self):
        # distinguish missing predictions from empty frames and conflicting locations
        original = [self.other.bounding_box]
        self.assertEqual(propose(original, [], self.size), ([], 'missing'))
        self.assertEqual(propose([], [], self.size), ([], 'empty'))
        self.assertEqual(propose(original, [self.primary], self.size)[1], 'disagree')
