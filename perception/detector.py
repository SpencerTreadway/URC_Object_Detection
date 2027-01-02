from perception.types import Detection, Frame
from ultralytics import YOLO
import numpy as np
import cv2
from perception.localization import clip_bounding_box

# --- Single-frame detection ---

class ObjectDetector:
    def __init__(self, model_path: str, confidence=0.5, image_size=640, device=None):
        # Load weights once for the lifetime of the camera stream.
        self.model = YOLO(model_path)
        self.options = dict(conf=confidence, imgsz=image_size, device=device, verbose=False)

    def detect(self, frame: Frame) -> list[Detection]:
        '''Return half-open pixel boxes on a BGR frame.'''

        # run inference on the color image and move the predicted boxes to CPU memory
        result = self.model.predict(source=frame.bgr, **self.options)[0]
        boxes = result.boxes.cpu().numpy()

        # Round outward so slicing retains every pixel intersecting the predicted box.
        detections = []
        for coords, cls, score in zip(boxes.xyxy, boxes.cls, boxes.conf):
            left, top = np.floor(coords[:2]).astype(int)
            right, bottom = np.ceil(coords[2:]).astype(int)
            box = (int(left), int(top), int(right), int(bottom))
            # keep headless predictions and previews on the same pixel grid
            box = clip_bounding_box(box, frame.bgr.shape)
            if box is None:
                continue
            detections.append(Detection(int(cls), result.names[int(cls)], float(score), box))

        return detections

# --- Detection visualization ---

def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    '''Draw half-open pixel boxes on a BGR image.'''

    image = image.copy()

    for detection in detections:
        # callers may also supply boxes from external annotations
        bounding_box = clip_bounding_box(detection.bounding_box, image.shape)
        if bounding_box is None:
            continue

        left, top, right, bottom = bounding_box
        cv2.rectangle(image, (left, top), (right - 1, bottom - 1), (0, 255, 0), 2)
        label = f'{detection.label} {detection.confidence:.2f}'
        cv2.putText(image, label, (left + 5, top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return image
