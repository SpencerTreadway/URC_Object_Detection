import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from perception.replay import replay
from perception.types import Frame
from perception.localization import get_bounding_box_distance

class ReplayTests(unittest.TestCase):
    def setUp(self):
        # Tiny extracted session with a non-default scale and high-bit depth samples.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        profile = {'width': 3, 'height': 1}
        metadata = {
            'color': dict(profile, camera_matrix=np.eye(3).ravel().tolist(), distortion_coefficients=[0] * 5),
            'depth': profile,
            'depth_scale_m_per_unit': 0.00025,
        }
        (self.path / 'intrinsics.json').write_text(json.dumps(metadata))
        (self.path / 'manifest.csv').write_text(
            'index,color_timestamp_ns,depth_timestamp_ns,rgb_file,depth_file\n'
            '0,1000000001,1001000001,color.png,depth.png\n'
            '1,1200000001,1200000000,color.png,depth.png\n'
        )

        # include a missing sample, a one-meter sample and the maximum uint16 value
        self.depth = np.array([[0, 4000, 65535]], dtype=np.uint16)
        cv2.imwrite(str(self.path / 'depth.png'), self.depth)
        cv2.imwrite(str(self.path / 'color.png'), np.full((1, 3, 3), [1, 2, 3], dtype=np.uint8))

    def test_recorded_frame(self):
        # check the shared frame fields and the exact recording timestamps
        frame = next(replay(self.path))
        self.assertIsInstance(frame, Frame)
        self.assertFalse(frame.aligned)
        self.assertEqual(frame.timestamp, 1.000000001)
        self.assertEqual(frame.delta_ms, -1)
        np.testing.assert_array_equal(frame.bgr[0, 0], [1, 2, 3])
        self.assertEqual(frame.depth_meters()[0, 1], 1)
        np.testing.assert_array_equal(frame.depth, self.depth, strict=True)

    def test_pacing_accounts_for_processing(self):
        # simulate 50 ms of work between frames recorded 200 ms apart
        with patch('perception.replay.time.monotonic_ns', side_effect=[0, 0, 50000000]), patch('perception.replay.time.sleep') as sleep:
            self.assertEqual([frame.index for frame in replay(self.path, realtime=True)], [0, 1])
            sleep.assert_called_once_with(0.15)

    def test_selected_raw_frame_cannot_localize(self):
        # select only the second frame and confirm its raw depth cannot localize a color box
        frames = list(replay(self.path, indices={1}))
        self.assertEqual([frame.index for frame in frames], [1])
        with self.assertRaises(ValueError):
            get_bounding_box_distance(frames[0], (0, 0, 3, 1))

    def test_unreadable_depth(self):
        (self.path / 'depth.png').write_bytes(b'broken')

        # include the frame index and damaged filename in the diagnostic
        with self.assertRaisesRegex(ValueError, r'Frame 0.*depth.png'):
            next(replay(self.path))
