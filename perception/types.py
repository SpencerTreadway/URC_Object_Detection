from dataclasses import dataclass

import numpy as np

# --- Sensor observations ---

@dataclass(slots=True)
class Frame:
    '''BGR image with source time in seconds and optional depth in sensor units.'''

    bgr: np.ndarray
    timestamp: float

    depth: np.ndarray | None = None
    camera_matrix: np.ndarray | None = None
    dist_coeffs: np.ndarray | None = None

    # Meters per unit. Aligned depth uses the color pixel grid.
    depth_scale: float | None = None
    aligned: bool = False

@dataclass(frozen=True)
class Detection:
    '''Object detection result from a single frame.'''

    class_id: int
    label: str
    confidence: float
    bounding_box: tuple[int, int, int, int]

# --- Fiducial marker observations ---

@dataclass(frozen=True, slots=True)
class MarkerObservation:
    '''ArUco marker position and bearing relative to the camera.'''

    marker_id: int

    x: float
    y: float
    z: float

    distance: float
    bearing: float
    elevation: float
