#!/usr/bin/env python3
"""Run a trained YOLO detector continuously on a camera stream."""

import argparse
from collections.abc import Callable

import cv2
import numpy as np
from ultralytics import YOLO

from camera_init import open_camera, read_frame
from perception.types import Detection, Frame

def parse_source(value: str) -> int | str:
    """Treat numeric sources as camera indices and other values as URLs."""

    try:
        return int(value)
    except ValueError:
        return value

# --- Single-frame detection ---

class ObjectDetector:
    def __init__(self, model_path: str, confidence=0.5, image_size=640, device=None):
        # Load weights once for the lifetime of the camera stream.
        self.model = YOLO(model_path)
        self.options = dict(conf=confidence, imgsz=image_size, device=device, verbose=False)

    def detect(self, frame: Frame, *, draw: bool = False) -> list[Detection]:
        '''Return half-open pixel boxes on a BGR frame. Only draw=True modifies the input.'''

        # run inference on the color image and move the predicted boxes to CPU memory
        result = self.model.predict(source=frame.bgr, **self.options)[0]
        boxes = result.boxes.cpu().numpy()

        # Round outward so slicing retains every pixel intersecting the predicted box.
        detections = []
        for coords, cls, score in zip(boxes.xyxy, boxes.cls, boxes.conf):
            left, top = np.floor(coords[:2]).astype(int)
            right, bottom = np.ceil(coords[2:]).astype(int)
            box = (int(left), int(top), int(right), int(bottom))
            detections.append(Detection(int(cls), result.names[int(cls)], float(score), box))

        # annotate the input only when the caller requests a preview
        if draw:
            frame.bgr[:] = result.plot()
        return detections

# --- Live capture ---

def run(
    model_path: str,
    source: int | str,
    confidence: float,
    image_size: int,
    device: str | None,
    *,
    on_detections: Callable[[list[Detection]], None] | None = None,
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
            detections = detector.detect(frame, draw=preview)

            # send the current observations to the caller, including empty results
            if on_detections is not None:
                on_detections(detections)

            # Headless consumers still receive callbacks on frames with no detections.
            if not preview:
                continue
            cv2.imshow('Object detection', frame.bgr)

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
