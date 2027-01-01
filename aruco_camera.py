import argparse
from collections.abc import Callable
from dataclasses import dataclass
import os
import shutil
import cv2
import numpy as np
import sys
import warnings

from camera_init import CALIBRATION_DIR, approximate_camera_matrix, load_calibration, open_camera, read_frame, scale_camera_matrix
from perception.types import Frame, MarkerObservation

# --- Marker profiles and detection ---

# Pose scale uses the black-bordered square, excluding the surrounding face.
MARKER_SIZES_M = {'test': 0.02, 'keyboard': 0.02, 'key': 0.01, 'route': 0.15}
DEFAULT_CALIBRATION = str(CALIBRATION_DIR / 'color_camera_calibration.npz')

@dataclass
class DetectorConfig:
    '''Settings that control which ArUco markers are detected.'''

    dictionary_name: str = "DICT_4X4_50"
    camera_source: int | str = 0
    window_name: str = "ArUco camera"
    marker_size_m: float = 0.02
    calibration_file: str | None = DEFAULT_CALIBRATION
    calibration_width: int = 640
    calibration_height: int = 480

def create_detector(dictionary_name: str):
    '''Create an ArUco detector from a predefined OpenCV dictionary.'''

    try:
        # get dictionary ID from the cv2.aruco module using the provided dictionary name
        dictionary_id = getattr(cv2.aruco, dictionary_name)
    except AttributeError as error:
        # raise a ValueError if the dictionary name is not found in cv2.aruco
        raise ValueError(f"Unknown ArUco dictionary: {dictionary_name}") from error

    # create the dictionary and detector parameters
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    parameters = cv2.aruco.DetectorParameters()

    # return the ArUco detector if it exists, otherwise return the dictionary and parameters
    if hasattr(cv2.aruco, "ArucoDetector"):
        return cv2.aruco.ArucoDetector(dictionary, parameters)
    return dictionary, parameters

def detect_markers(frame, detector):
    '''Return marker corners, IDs, and rejected candidates for one frame.'''

    # if the detector is a tuple (dictionary, parameters), use cv2.aruco.detectMarkers
    if isinstance(detector, tuple):
        # unpack the dictionary and parameters from the detector tuple
        dictionary, parameters = detector
        # use cv2.aruco.detectMarkers to detect markers in the frame
        return cv2.aruco.detectMarkers(frame, dictionary, parameters=parameters)
    # if the detector is an ArUcoDetector object, use its detectMarkers method
    return detector.detectMarkers(frame)

def draw_marker_corners(frame: np.ndarray, corners) -> None:
    '''Draw a visible point at each corner of every detected marker.'''

    # iterate through the detected marker corners
    for marker_corners in corners:
        # reshape the marker corners to a 4x2 array and draw a circle at each corner on the frame
        for x, y in marker_corners.reshape(4, 2):
            cv2.circle(
                frame,
                (int(round(x)), int(round(y))),
                5,
                (0, 255, 255),
                -1,
                lineType=cv2.LINE_AA,
            )

# --- Pose in camera coordinates ---

def estimate_marker_poses(corners, marker_size_m: float, camera_matrix: np.ndarray, dist_coeffs: np.ndarray | None):
    '''Estimate each marker's rotation and translation from the camera.'''

    # calculate half the size of the marker in meters
    half_size = marker_size_m / 2
    # IPPE_SQUARE requires this corner order with the origin at the marker center.
    object_points = np.array(
        [
            [-half_size, half_size, 0], # top-left corner
            [half_size, half_size, 0], # top-right corner
            [half_size, -half_size, 0], # bottom-right corner
            [-half_size, -half_size, 0], # bottom-left corner
        ],
        dtype=np.float32,
    )

    # initialize lists to hold the rotation and translation vectors for each detected marker
    rvecs = []
    tvecs = []
    for marker_corners in corners:
        # reshape the marker corners to a 4x2 array and convert to float32
        image_points = marker_corners.reshape(4, 2).astype(np.float32)
        # use cv2.solvePnP to estimate the rotation and translation vectors for the marker
        solved, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        # check if the pose estimation was successful; if not, raise a RuntimeError
        if not solved:
            raise RuntimeError("OpenCV could not estimate the marker pose")
        # append the estimated rotation and translation vectors to the respective lists
        rvecs.append(rvec)
        tvecs.append(tvec)
    # convert the lists of rotation and translation vectors to numpy arrays and return them
    return np.asarray(rvecs), np.asarray(tvecs)

def describe_pose(marker_id: int, translation: np.ndarray) -> MarkerObservation:
    '''Return x, y, z, distance, horizontal, and vertical bearing in degrees.'''

    # reshape the translation vector to a 3-element array and unpack the x, y, z coordinates
    x, y, z = translation.reshape(3)
    # calculate the Euclidean distance from the camera to the marker
    distance = float(np.linalg.norm([x, y, z]))
    # calculate the horizontal bearing in degrees using arctangent of x and z
    horizontal_bearing = float(np.degrees(np.arctan2(x, z)))
    # calculate the vertical bearing in degrees using arctangent of -y and z
    vertical_bearing = float(np.degrees(np.arctan2(-y, z)))
    # return the x, y, z coordinates, distance, horizontal bearing, and vertical bearing as floats
    return MarkerObservation(
        marker_id=marker_id,
        x=float(x),
        y=float(y),
        z=float(z),
        distance=distance,
        bearing=horizontal_bearing,
        elevation=vertical_bearing,
    )

# --- Preview and diagnostics ---

def clear_console() -> None:
    '''Clear the terminal without failing when output is redirected.'''
    if not sys.stdout.isatty():
        return
    command = shutil.which("clear") if os.name != "nt" else shutil.which("cls")
    if command:
        os.system(command)

def print_detection_table(detections: list[MarkerObservation]) -> None:
    '''Print the current marker poses in a compact, stable table.'''

    clear_console()
    print("ArUco detections (camera coordinates; x right, y down, z forward)")
    print("ID    X (m)    Y (m)    Z (m)   Dist (m)  Bearing  Elevation")
    print("----  -------  -------  -------  --------  -------  ---------")
    if not detections:
        print("none")
        return
    for marker in sorted(detections, key=lambda m: m.marker_id):
        print(
            f"{marker.marker_id:>4}  {marker.x:>7.3f}  {marker.y:>7.3f}  {marker.z:>7.3f}  "
            f"{marker.distance:>8.3f}  {marker.bearing:>6.1f} deg  {marker.elevation:>8.1f} deg"
        )

def show_preview(window_name: str, frame: Frame, detections: list[MarkerObservation]) -> bool:
    '''Display bench diagnostics and return whether the user requested exit.'''
    print_detection_table(detections)
    cv2.imshow(window_name, frame.bgr)
    return (cv2.waitKey(1) & 0xFF) in (ord("q"), 27)

# --- Frame inference ---

class MarkerDetector:
    '''Estimate marker poses from externally supplied BGR frames.'''

    def __init__(self, config: DetectorConfig):
        self.config = config
        self.detector = create_detector(config.dictionary_name)
        self.size = (config.calibration_width, config.calibration_height)
        self.fallback = None

    def _calibration(self, frame: Frame) -> tuple[np.ndarray, np.ndarray | None]:
        # Frame intrinsics already match this image and its distortion model.
        if frame.camera_matrix is not None:
            return frame.camera_matrix, frame.dist_coeffs
        if not self.config.calibration_file:
            warnings.warn('Approximate calibration gives unreliable distances', stacklevel=2)
            return approximate_camera_matrix(frame.bgr), None

        # load the fallback calibration once and scale it to the current frame size
        if self.fallback is None:
            self.fallback = load_calibration(self.config.calibration_file, self.size)
        matrix, dist = self.fallback
        return scale_camera_matrix(matrix, self.size, frame.bgr.shape[1::-1]), dist

    def detect(self, frame: Frame, *, draw: bool = False) -> list[MarkerObservation]:
        '''Return poses in camera coordinates. Only draw=True modifies the input.'''

        # locate marker corners in grayscale and skip pose estimation for empty frames
        image = frame.bgr
        corners, ids, _ = detect_markers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), self.detector)
        if ids is None:
            return []

        # estimate each pose using the configured physical marker size in meters
        matrix, dist = self._calibration(frame)
        size = self.config.marker_size_m
        rvecs, tvecs = estimate_marker_poses(corners, size, matrix, dist)

        # draw the marker outline and local axes only when a preview is requested
        if draw:
            cv2.aruco.drawDetectedMarkers(image, corners, ids)
            draw_marker_corners(image, corners)
            for rvec, tvec in zip(rvecs, tvecs):
                cv2.drawFrameAxes(image, matrix, dist, rvec, tvec, size / 2)

        # pair each translation vector with its detected marker ID
        return [describe_pose(int(marker), tvec) for marker, tvec in zip(ids.flatten(), tvecs)]

# --- Live capture and command line ---

def run(config: DetectorConfig, *, on_detections: Callable[[list[MarkerObservation]], None] | None = None, preview: bool = False,) -> None:
    '''Capture frames and optionally deliver detections, including empty frames.'''

    detector = MarkerDetector(config)
    camera = open_camera(config.camera_source)
    try:
        # continuously capture frames from the camera and process them until the user presses 'q' or Escape
        while True:
            # read a frame from the camera
            frame = read_frame(camera)

            # deliver observations to the callback even when no markers are visible
            detections = detector.detect(frame, draw=preview)
            if on_detections is not None:
                on_detections(detections)
            if preview and show_preview(config.window_name, frame, detections):
                break
    finally:
        # release the camera and destroy all OpenCV windows when exiting the loop
        camera.release()
        if preview:
            cv2.destroyAllWindows()

def parse_source(value: str) -> int | str:
    '''Treat numeric command-line sources as camera indices.'''

    try:
        return int(value)
    except ValueError:
        return value

def main() -> None:
    # create an argument parser to handle command-line arguments for the script
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or stream URL (default: 0)",
    )
    parser.add_argument(
        "--dictionary",
        default="DICT_4X4_50",
        help="OpenCV predefined ArUco dictionary name",
    )
    parser.add_argument('--profile', choices=MARKER_SIZES_M, default='test')
    parser.add_argument(
        "--marker-size",
        type=float,
        default=None,
        metavar="METERS",
        help="Override profile with black-bordered marker side in meters",
    )
    parser.add_argument(
        "--calibration",
        metavar="FILE.npz",
        default=DEFAULT_CALIBRATION,
        help="NPZ calibration file (default: calibration/color_camera_calibration.npz)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the preview window or detection table",
    )
    args = parser.parse_args()

    # create a DetectorConfig object using the parsed command-line arguments and run the main detection loop
    config = DetectorConfig(
        dictionary_name=args.dictionary,
        camera_source=parse_source(args.source),
        marker_size_m=MARKER_SIZES_M[args.profile] if args.marker_size is None else args.marker_size,
        calibration_file=args.calibration,
    )
    # run the main detection loop with the specified configuration
    run(config, preview=not args.headless)

if __name__ == "__main__":
    main()
