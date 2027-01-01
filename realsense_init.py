import numpy as np
import cv2

from perception.types import Frame

# --- Stream setup ---

def try_start_camera():
    # Keep offline depth processing independent of the hardware SDK.
    import pyrealsense2 as rs

    # RealSense needs both color and depth enabled together for the profile to include both streams
    candidates = [
        (640, 480, 30),
        (640, 480, 15),
    ]

    # try each candidate setting until one works
    last_error = None  # store the last error encountered while trying to start the camera

    # iterate over each candidate setting
    for width, height, fps in candidates:
        # attempt to start the camera with the current candidate setting
        pipeline = rs.pipeline()
        # create a new configuration for the pipeline
        config = rs.config()
        # enable both color and depth streams with the current candidate setting
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

        try:
            # try to start the camera with the current configuration
            profile = pipeline.start(config)
            # if successful, return the pipeline, profile, and settings used
            return pipeline, profile, (width, height, fps)
        # if starting the pipeline failed, catch the exception and try the next candidate setting
        except RuntimeError as exc:
            # store the last error encountered while trying to start the camera
            last_error = exc
            # attempt to stop the pipeline to clean up resources
            try:
                # stop the pipeline to release any resources it may have acquired
                pipeline.stop()
            # continue to the next candidate setting
            except Exception:
                pass

    # if none of the candidate settings worked, raise an error with the last encountered exception
    raise RuntimeError(f"No supported combined color+depth stream was available for this RealSense device: {last_error}")

def camera_matrix_from_intrinsics(intrinsics) -> np.ndarray:
    '''Construct a camera matrix from RealSense stream intrinsics.'''

    # construct the camera matrix from the intrinsic parameters
    return np.array(
        [
            [intrinsics.fx, 0, intrinsics.ppx],
            [0, intrinsics.fy, intrinsics.ppy],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )

# --- Synchronized color and depth ---

def create_color_depth_alignment():
    '''Create an alignment object that maps depth pixels to the color frame.'''

    import pyrealsense2 as rs

    return rs.align(rs.stream.color)

def wait_for_color_and_depth_frames(pipeline, alignment=None, timeout_ms=None):
    '''Return color and depth frames, optionally aligned to the color frame.'''

    # wait for frames from the RealSense pipeline, with an optional timeout
    if timeout_ms is None:
        frames = pipeline.wait_for_frames()
    # if a timeout is specified, wait for frames with the given timeout
    else:
        frames = pipeline.wait_for_frames(timeout_ms)
    # if an alignment object is provided, align the frames to the color frame
    if alignment is not None:
        frames = alignment.process(frames)
    return frames.get_color_frame(), frames.get_depth_frame()

def read_realsense_frame(pipeline, alignment=None, timeout_ms: int | None = None) -> Frame:
    '''Capture a BGR frame and optional depth. Use create_color_depth_alignment() for color boxes.'''

    # require a color frame even when the depth stream has no matching sample
    color, depth = wait_for_color_and_depth_frames(pipeline, alignment, timeout_ms)
    if not color:
        raise RuntimeError('Could not read a color frame from the RealSense camera')

    # Copy SDK buffers so later captures cannot invalidate these pixels.
    intrinsics = color.profile.as_video_stream_profile().get_intrinsics()

    # convert the SDK timestamp from milliseconds to seconds and retain raw depth units
    return Frame(
        bgr=np.asanyarray(color.get_data()).copy(),
        timestamp=color.get_timestamp() / 1000,
        depth=np.asanyarray(depth.get_data()).copy() if depth else None,
        camera_matrix=camera_matrix_from_intrinsics(intrinsics),
        dist_coeffs=np.asarray(intrinsics.coeffs, dtype=np.float64),
        depth_scale=float(depth.get_units()) if depth else None,
        aligned=bool(depth) and alignment is not None,
    )

# --- Depth measurements ---

def get_depth_distance(depth_frame, x: int, y: int) -> float:
    '''Return the distance in meters at one depth-frame pixel.'''

    return float(depth_frame.get_distance(x, y))

def orange_hammer_mask(frame: np.ndarray) -> np.ndarray:
    '''Initial HSV heuristic for saturated orange plastic in a BGR frame.'''

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 90, 80), (22, 255, 255)) > 0

def get_bounding_box_distance(frame: Frame, bounding_box: tuple[int, int, int, int], mask: np.ndarray | None = None) -> float:
    '''Median axial depth in meters. Color boxes and masks require color-aligned Z16.'''

    # verify that color box coordinates can index the depth array in this frame
    if frame.depth is None:
        raise ValueError('Depth data is required to measure distance')
    if frame.depth_scale is None or not np.isfinite(frame.depth_scale) or frame.depth_scale <= 0:
        raise ValueError('Depth scale must be positive and finite')
    if not frame.aligned or frame.depth.shape != frame.bgr.shape[:2]:
        raise ValueError('Depth data must be aligned to the color frame')

    depth = np.asanyarray(frame.depth)
    height, width = depth.shape
    left, top, right, bottom = bounding_box

    # Clip before slicing so negative box edges cannot wrap around the image.
    roi = np.s_[max(0, top):min(height, max(0, bottom)), max(0, left):min(width, max(0, right))]
    pixels = depth[roi]

    # Zero marks missing depth. Restrict the same region to foreground when available.
    valid = pixels > 0
    if mask is not None:
        if mask.shape != depth.shape:
            raise ValueError('Expected a full-frame mask matching the depth image')
        valid &= mask[roi].astype(bool)

    if not valid.any():
        raise RuntimeError('No valid depth data was found in the bounding box')

    # Convert the median from sensor units to meters once per box.
    return float(np.median(pixels[valid]) * frame.depth_scale)
