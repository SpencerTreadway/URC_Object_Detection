import argparse
from collections.abc import Callable
import os
import shutil
import sys

import cv2

from camera_init import open_camera, read_frame
from perception.aruco import DEFAULT_CALIBRATION, MARKER_SIZES_M, DetectorConfig, MarkerDetector
from perception.types import Frame, MarkerObservation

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

# --- Command-line options ---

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

    # the profile supplies physical scale independently of the marker dictionary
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

    # an explicit side length overrides the selected profile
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
