'''Read raw RGB-D pairs produced by extract_db3_frames.py.'''

import csv
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from perception.types import Frame

# --- Recorded observations ---

@dataclass(slots=True, kw_only=True)
class RecordedFrame(Frame):
    '''Keep exact source times alongside the shared color timestamp in seconds.'''

    index: int
    color_timestamp_ns: int
    depth_timestamp_ns: int

    @property
    def delta_ms(self) -> float:
        # subtract the original nanosecond timestamps before converting to milliseconds
        return (self.color_timestamp_ns - self.depth_timestamp_ns) / 1e6

    def depth_meters(self) -> np.ndarray:
        '''Convert on demand, preserving zero for missing samples.'''
        if self.depth_scale is None:
            raise ValueError('Recording has no depth_scale_m_per_unit')
        return self.depth * self.depth_scale

# --- Manifest playback ---

def _read_image(path: Path, index: int, profile: dict, depth: bool) -> np.ndarray:
    # get the expected array shape and pixel type from the stream profile
    size = (profile['height'], profile['width'])
    shape = size if depth else (*size, 3)
    dtype = np.uint16 if depth else np.uint8

    # preserve the original 16-bit depth samples during decoding
    try:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED if depth else cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError(f'Frame {index}: cannot decode {path}') from error

    # report the frame number and filename when an extracted image is unusable
    if image is None:
        raise ValueError(f'Frame {index}: missing or unreadable image {path}')
    if image.shape != shape or image.dtype != dtype:
        raise ValueError(f'Frame {index}: expected {shape} {np.dtype(dtype)} at {path}, got {image.shape} {image.dtype}')
    return image

def replay(session: Path, *, realtime: bool = False, indices: set[int] | None = None) -> Iterator[RecordedFrame]:
    '''Advance once per next() call, optionally pacing delivery by color time.'''

    # load color calibration and the recorded meters per depth unit once per session
    info = json.loads((session / 'intrinsics.json').read_text())
    color = info['color']
    scale = info['depth_scale_m_per_unit']
    if scale is not None and (not np.isfinite(scale) or scale <= 0):
        raise ValueError(f'Invalid depth scale in {session}/intrinsics.json')

    # follow the original manifest order on every pass
    with (session / 'manifest.csv').open(newline='') as manifest:
        start_ns = None
        for row in csv.DictReader(manifest):
            index = int(row['index'])

            # skip unrequested rows before decoding either image
            if indices is not None and index not in indices:
                continue

            # retain exact source times and expose color time in seconds to the detectors
            color_ns = int(row['color_timestamp_ns'])
            frame = RecordedFrame(
                index=index,
                color_timestamp_ns=color_ns,
                depth_timestamp_ns=int(row['depth_timestamp_ns']),
                timestamp=color_ns / 1e9,
                bgr=_read_image(session / row['rgb_file'], index, color, False),
                depth=_read_image(session / row['depth_file'], index, info['depth'], True),
                camera_matrix=np.array(color['camera_matrix']).reshape(3, 3),
                dist_coeffs=np.array(color['distortion_coefficients']),
                depth_scale=scale,

                # the manifest points to raw depth even when aligned copies exist
                aligned=False,
            )

            # Absolute deadlines account for decoding and processing without dropping rows.
            if realtime:
                if start_ns is None:
                    start_ns = time.monotonic_ns() - color_ns
                remaining = start_ns + color_ns - time.monotonic_ns()
                if remaining > 0:
                    time.sleep(remaining / 1e9)
            yield frame
