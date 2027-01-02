'''Exercise detector output and visualization without weights or a camera.'''

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from perception.types import Detection, Frame

@unittest.skipUnless(find_spec('ultralytics'), 'Requires requirements/yolo.txt')
class DetectorTests(unittest.TestCase):
    def setUp(self):
        from perception.detector import ObjectDetector

        # mimic the CPU arrays returned by Ultralytics after inference
        self.frame = Frame(np.zeros((40, 80, 3), np.uint8), 1.0)
        self.result = Mock(names={0: 'tool'})
        self.model = self.enterContext(patch('perception.detector.YOLO'))
        self.model.return_value.predict.return_value = [self.result]
        self.detector = ObjectDetector('test.pt')

    def predict(self, boxes):
        self.result.boxes.cpu.return_value.numpy.return_value = SimpleNamespace(
            xyxy=np.asarray(boxes).reshape(-1, 4),
            cls=np.zeros(len(boxes)),
            conf=np.full(len(boxes), 0.75),
        )
        return self.detector.detect(self.frame)

    def test_headless_model_reuse(self):
        # a frame without predictions must never repeat the previous result
        with patch('cv2.imshow', side_effect=AssertionError('Unexpected window')):
            self.assertEqual(self.predict([[1.2, 2.4, 6.1, 9]]), [Detection(0, 'tool', .75, (1, 2, 7, 9))])
            self.assertEqual(self.predict([]), [])

        self.model.assert_called_once_with('test.pt')
        self.result.plot.assert_not_called()
        self.assertFalse(self.frame.bgr.any())

    def test_clip_before_returning_predictions(self):
        # retain a partial box and discard fully outside and empty boxes
        results = self.predict([[-5, 20, 82, 45], [81, 1, 90, 2], [4, 4, 4, 8]])
        self.assertEqual(results, [Detection(0, 'tool', .75, (0, 20, 80, 40))])

    def test_preview_preserves_input(self):
        from perception.detector import draw_detections

        preview = draw_detections(self.frame.bgr, self.predict([[2, 3, 35, 25]]))
        self.assertTrue(preview.any())
        self.assertFalse(self.frame.bgr.any())
