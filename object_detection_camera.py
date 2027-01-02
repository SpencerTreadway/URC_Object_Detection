#!/usr/bin/env python3
"""Run a trained YOLO detector continuously on a camera stream."""

import argparse
from collections.abc import Callable

import cv2

from camera_init import open_camera, read_frame
from perception.localization import localize_detections
from perception.types import Detection, LocalizedDetection
from perception.detector import ObjectDetector, draw_detections

def parse_source(value: str) -> int | str:
    """Treat numeric sources as camera indices and other values as URLs."""

    try:
        return int(value)
    except ValueError:
        return value

# --- Live capture ---

def run(
    model_path: str,
    source: int | str,
    confidence: float,
    image_size: int,
    device: str | None,
    *,
    on_detections: Callable[[list[Detection]], None] | None = None,
    on_localizations: Callable[[list[LocalizedDetection]], None] | None = None,
    preview: bool = True,
) -> None:
    """Capture frames and draw detections until q or Escape is pressed."""

    # initialize the detector and camera once for the capture loop
    detector = ObjectDetector(model_path, confidence, image_size, device)
    camera = open_camera(source)
    try:
        while True:
            # capture a frame and run inference before drawing the preview window
            frame = read_frame(camera)
            detections = detector.detect(frame)

            # send the current observations to the caller, including empty results
            if on_detections is not None:
                on_detections(detections)

            # localize the detections
            localized_detections = localize_detections(frame, detections)

            if on_localizations is not None:
                on_localizations(localized_detections)

            # Headless consumers still receive callbacks on frames with no detections.
            if not preview:
                continue
            cv2.imshow('Object detection', draw_detections(frame.bgr, detections))

            # wait for a key press and exit if q or Escape is pressed
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        # release the camera and close the window
        camera.release()
        if preview:
            cv2.destroyAllWindows()

# --- Command line ---

def main() -> None:
    # parse command-line arguments
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="Path to trained weights, for example runs/detect/orange_hammer/weights/best.pt",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or stream URL (default: 0)",
    )
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device, such as cpu, mps, or 0 (default: Ultralytics auto-select)",
    )
    args = parser.parse_args()
    # run the object detector on the camera stream
    run(
        args.model,
        parse_source(args.source),
        args.conf,
        args.imgsz,
        args.device,
    )

if __name__ == "__main__":
    main()
