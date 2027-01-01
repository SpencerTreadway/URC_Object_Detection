import cv2
import numpy as np
import sys
import time
import warnings
from pathlib import Path

from perception.types import Frame

CALIBRATION_DIR = Path(__file__).resolve().parent / 'calibration'

# --- Camera capture ---

def open_camera(source: int | str) -> cv2.VideoCapture:
    '''Open a camera index or a video stream URL.'''

    # determine the appropriate backend for the camera based on the operating system
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    # create a VideoCapture object with the specified source and backend
    camera = cv2.VideoCapture(source, backend)

    # check if the camera was successfully opened; if not, release it and raise a RuntimeError
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open camera source: {source}. Try another camera index." # D415 color stream may be distinct from its depth/IR streams.
        )

    # Request the resolution assumed by the legacy color calibration.
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    # return the VideoCapture object
    return camera

def read_frame(camera: cv2.VideoCapture) -> Frame:
    '''Timestamp a BGR image at receipt using the host monotonic clock.'''

    # check the capture result before passing the image to a detector
    success, image = camera.read()
    if not success or image is None:
        raise RuntimeError('Could not read a frame from the camera')
    return Frame(bgr=image, timestamp=time.monotonic())

# --- Calibration and image geometry ---

def load_calibration(path: str, expected_size: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    '''Load camera_matrix and distortion coefficients from an NPZ file.'''

    # Legacy archives omit the stream size, so the configured resolution is an assumption.
    with np.load(path) as calibration:
        if expected_size is not None:
            if 'size' not in calibration:
                warnings.warn(f'{path} lacks resolution metadata. Assuming {expected_size}', stacklevel=2)
            elif tuple(calibration['size']) != expected_size:
                raise ValueError(f'Calibration resolution differs from configured {expected_size}')
        return calibration['K'], calibration['dist']

def scale_camera_matrix(
    camera_matrix: np.ndarray,
    calibration_size: tuple[int, int],
    frame_size: tuple[int, int],
) -> np.ndarray:
    '''Scale calibration intrinsics when the capture resolution differs.'''

    # unpack the calibration and frame sizes into width and height
    calibration_width, calibration_height = calibration_size
    frame_width, frame_height = frame_size
    # Scaling assumes a resize with the same field of view. A crop also shifts the principal point.
    scale_x = frame_width / calibration_width
    scale_y = frame_height / calibration_height
    # create a copy of the camera matrix to avoid modifying the original one
    scaled_matrix = camera_matrix.astype(np.float64, copy=True)
    # scale the focal lengths and principal point coordinates by the calculated factors
    scaled_matrix[0, 0] *= scale_x
    scaled_matrix[1, 1] *= scale_y
    scaled_matrix[0, 2] *= scale_x
    scaled_matrix[1, 2] *= scale_y
    # return the scaled camera matrix
    return scaled_matrix

def approximate_camera_matrix(frame) -> np.ndarray:
    '''Create rough intrinsics for testing when no calibration is available.'''

    # get the height and width of the frame
    height, width = frame.shape[:2]
    # use the width as the focal length
    focal_length = width
    # create and return a rough camera matrix with the focal length and principal point at the center of the frame
    return np.array(
        [
            [focal_length, 0, width / 2], # focal length in x direction, 0 skew, principal point x
            [0, focal_length, height / 2], # 0 skew, focal length in y direction, principal point y
            [0, 0, 1], # homogeneous coordinate
        ],
        dtype=np.float32,
    )
