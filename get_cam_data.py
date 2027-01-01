import numpy as np
import pyrealsense2 as rs

from camera_init import CALIBRATION_DIR
from realsense_init import camera_matrix_from_intrinsics, try_start_camera

# --- RealSense calibration capture ---

def main() -> int:
    # check for a connected device before starting the streams
    device_count = len(rs.context().query_devices())
    if device_count == 0:
        print("No RealSense camera detected. Please connect a supported Intel RealSense device.")
        return 1

    # start the pipeline and keep the profile selected by the camera
    pipeline = None
    try:
        pipeline, profile, settings = try_start_camera()

        # Read the active profiles because intrinsics depend on the selected stream mode.
        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        color_intrinsics = color_stream.get_intrinsics()
        color_camera_matrix = camera_matrix_from_intrinsics(color_intrinsics)

        # read the depth intrinsics separately since the two cameras have different optics
        depth_stream = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        depth_intrinsics = depth_stream.get_intrinsics()
        depth_camera_matrix = camera_matrix_from_intrinsics(depth_intrinsics)

        # Record each stream size so later pose estimates can check the calibration.
        CALIBRATION_DIR.mkdir(exist_ok=True)
        for name, matrix, intrinsics in [
            ('color', color_camera_matrix, color_intrinsics),
            ('depth', depth_camera_matrix, depth_intrinsics),
        ]:
            np.savez(
                CALIBRATION_DIR / f'{name}_camera_calibration.npz',
                K=matrix,
                dist=intrinsics.coeffs,
                size=(intrinsics.width, intrinsics.height),
            )

        # display the active settings and calibration values for both streams
        print(f"Using RealSense camera settings: {settings}")
        print("Color Intrinsic Camera Matrix:\n", color_camera_matrix)
        print("Color Distortion Coefficients:", color_intrinsics.coeffs)
        print("Depth Intrinsic Camera Matrix:\n", depth_camera_matrix)
        print("Depth Distortion Coefficients:", depth_intrinsics.coeffs)
        print(f'Saved calibration files in {CALIBRATION_DIR}')
        return 0

    except RuntimeError as exc:
        print(f"Unable to start the RealSense pipeline: {exc}")
        return 1
    finally:
        # attempt to stop the pipeline to release resources, regardless of whether an error occurred
        try:
            pipeline.stop()
        except Exception:
            pass

if __name__ == "__main__":
    raise SystemExit(main())
