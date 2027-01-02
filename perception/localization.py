from perception.types import Frame, Detection, LocalizedDetection
import numpy as np

# --- Bounding box geometry ---

def clip_bounding_box(bounding_box: tuple[int, int, int, int], image_shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
    '''Return a bounding box clipped to the image dimensions, or None if it is outside.'''

    left, top, right, bottom = bounding_box
    height, width = image_shape[:2]

    # clip the box to the image dimensions
    left = max(0, min(left, width))
    top = max(0, min(top, height))
    right = max(0, min(right, width))
    bottom = max(0, min(bottom, height))

    # return None if the box is completely outside the image
    if left >= right or top >= bottom:
        return None

    return (left, top, right, bottom)

# --- Depth estimation ---

def get_bounding_box_distance(frame: Frame, bounding_box: tuple[int, int, int, int], mask: np.ndarray | None = None) -> float | None:
    '''Median axial depth in meters. Color boxes and masks require color-aligned Z16.'''

    # verify that color box coordinates can index the depth array in this frame
    if frame.depth is None:
        return None
    if frame.depth_scale is None or not np.isfinite(frame.depth_scale) or frame.depth_scale <= 0:
        raise ValueError('Depth scale must be positive and finite')
    if not frame.aligned or frame.depth.shape != frame.bgr.shape[:2]:
        raise ValueError('Depth data must be aligned to the color frame')

    depth = np.asanyarray(frame.depth)

    # clip the bounding box before indexing the depth image
    box = clip_bounding_box(bounding_box, frame.bgr.shape)
    if box is None:
        return None
    left, top, right, bottom = box

    # slice the depth image to the bounding box and compute the median of valid pixels
    roi = np.s_[top:bottom, left:right]
    pixels = depth[roi]

    # Zero marks missing depth. Restrict the same region to foreground when available.
    valid = pixels > 0
    if mask is not None:
        if mask.shape != depth.shape:
            raise ValueError('Expected a full-frame mask matching the depth image')
        valid &= mask[roi].astype(bool)

    if not valid.any():
        return None

    # Convert the median from sensor units to meters once per box.
    return float(np.median(pixels[valid]) * frame.depth_scale)

# --- Detection and localization ---

def localize_detections(frame: Frame, detections: list[Detection], mask: np.ndarray | None = None) -> list[LocalizedDetection]:
    '''Preserve detection order and use None for unavailable axial depth in meters.'''

    localized = []

    for detection in detections:
        # associate each detection with its available depth measurement
        depth_m = get_bounding_box_distance(frame, detection.bounding_box, mask)
        localized.append(LocalizedDetection(detection, depth_m))

    return localized
