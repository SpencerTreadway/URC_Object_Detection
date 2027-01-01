'''Check benchmark accounting with synthetic predictions and known timings.'''

import unittest

from scripts.benchmark_detection import classify, latency, summarize

class DetectionBenchmarkTests(unittest.TestCase):
    def test_outcomes(self):
        # distinguish a missing prediction from a prediction with insufficient overlap
        target = (0, 0, 10, 10)
        self.assertEqual(classify([target], [(0, 0, 5, 10)]), ('localized', 0.5))
        self.assertEqual(classify([target], [(0, 0, 4, 10)]), ('poor_overlap', 0.4))
        self.assertEqual(classify([target], []), ('missed', 0))
        self.assertEqual(classify([], [target]), ('false_alarm', 0))
        self.assertEqual(classify([], []), ('quiet', 0))
        with self.assertRaises(ValueError):
            classify([target, target], [target])

    def test_box_and_frame_counts(self):
        # two detections on a background frame count as one alert and two false boxes
        rows = [
            dict(positive=1, detections=2, outcome='localized'),
            dict(positive=1, detections=1, outcome='poor_overlap'),
            dict(positive=0, detections=2, outcome='false_alarm'),
            dict(positive=0, detections=0, outcome='quiet'),
        ]
        result = summarize(rows)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 4, 1))
        self.assertEqual(result['alert_rate'], 0.5)
        self.assertIsNone(summarize(rows[:2])['alert_rate'])
        self.assertIsNone(summarize(rows[2:])['recall'])

    def test_latency_units(self):
        # 20 ms per image on average means 50 sequential frames per second
        samples = [dict(total_ms=t, preprocess=1, inference=t-3, postprocess=2) for t in (10, 30)]
        result = latency(samples)
        self.assertEqual(result['fps'], 50)
        self.assertEqual(result['p95_ms'], 29)
        self.assertEqual(result['inference_ms'], 17)
