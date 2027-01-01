# Orange hammer RGB-D registration report

**Status** — The extracted depth is on the raw depth grid. Both original bags contain extrinsics. Projection reduced the median absolute horizontal midpoint offset from **9.75 to 4.25 px** over eight paired views. Three worsened and two more lacked paired measurements. Keep raw depth out of localization. These data do not establish grasp accuracy.

## 1. Establish the calibration

The two sessions under `image_processing/frames/orange_hammer/` are `table_01` (s00) and `table_02` (s01). Their manifests pair images by time. The extractor writes raw depth to `depth/` and optionally projects a separate copy to `aligned_depth/`. Replay reads the raw path and sets `aligned=False`.

Both streams are 1280 × 720. The color and depth focal lengths along x are approximately 923.50 and 901.81 pixels respectively. Both sessions report zero distortion coefficients and 0.001 m per depth unit. Zero means missing. The current extracted JSON files omit extrinsics and registration flags.

For reproduction, for each JSON `source_recording`, open the matching DB3 under `image_processing/realsense_recordings/orange_hammer/` in SQLite read-only mode. Use [the extractor](../../extract_db3_frames.py) functions `read_topic_ids` and `depth_to_color_transform`. The reference-to-stream transforms live at:

- `/device_0/sensor_0/Depth_0/tf/ref_0`
- `/device_0/sensor_1/Color_0/tf/ref_0`

Both bags yielded this depth-to-color transform, with translation in metres. Use the bag values directly in code.

```text
 0.999971  -0.001002  -0.007571   0.014838
 0.001016   0.999998   0.001868  -0.000014
 0.007569  -0.001875   0.999970   0.000423
 0          0          0          1
```

For another session, stop real-data projection if the transform or scale is missing. Continue synthetic tests and request a recording with extrinsics or SDK-aligned depth. For nonzero distortion, verify the model, undistort depth rays and apply color distortion when projecting to the original color image. The current helper rejects nonzero coefficients.

## 2. Check the math before inspecting images

Passed all seven synthetic cases in `tests/test_registration.py`. Exercise `register_depth` directly. Use 9 × 5 images, both focal lengths 100 px, principal point (4, 2), scale 0.001 m/unit and identity rotation unless stated. Set unspecified pixels to zero. Coordinates below are (column, row), indexed in NumPy as [row, column].

| Case | Input and translation | Expected output | Observed |
|---|---|---|---|
| Identity | Sparse uint16 image, zero translation | Identical array including holes | Pass |
| Invalid | All zeros, +0.1 m along Z | All zeros | Pass |
| Shift | 1000 at (4, 2), +0.02 m along X | 1000 at (6, 2) | Pass |
| Collision | 1000 at (4, 2) and 2000 at (5, 2), same X shift | Only 1000 at (6, 2) | Pass |
| Rotation | 1000 at (5, 2), +90° about Z, zero translation | 1000 at (4, 3) | Pass |
| Color Z | 1000 at (4, 2), +0.1 m along Z | 1100 at (4, 2) | Pass |
| Clipping | 1000 at (8, 2), +0.02 m along X | All zeros | Pass |

The collision follows from the horizontal shift fₓ tₓ / Z. The nearer point shifts two pixels, the farther one shifts one. Require exact integer outputs for these fixtures.

All 28 tests passed. Additional checks cover rejection of nonzero distortion, invalid neighbors, large gaps and the replay-to-localization guard. [Replay](../../perception/replay.py) always yields raw frames with `aligned=False`. [Box distance](../../realsense_init.py) rejects them even when the two arrays have identical dimensions.

## 3. Before and after

Rows follow the table below. Columns show RGB, raw depth edges in orange and projected edges in cyan. Darkened regions have zero depth. White ticks mark the RGB reference, the box spans the scan, and magenta marks the crossing interval three pixels below the scan for visibility. Click a frame number for the full comparison.

![s00 boundary crops](../../calibration/overlays/s00_detail.png)

![s01 boundary crops](../../calibration/overlays/s01_detail.png)

| Session | Frame | Z (m) | RGB − depth (ms) | RGB (x, y) | Raw Δx (px) | Projected Δx (px) |
|---|---|---:|---:|---|---|---|
| s00 | [0](../../calibration/overlays/s00_000.jpg) | 1.001 | +18.20 | (638, 505) | (10, 11) | (-2, 2) |
| s00 | [32](../../calibration/overlays/s00_032.jpg) | 0.954 | -5.99 | (506, 296) | (9, 15) | (-5, 0) |
| s00 | [129](../../calibration/overlays/s00_129.jpg) | 0.813 | +23.45 | (572, 332) | — | — |
| s00 | [161](../../calibration/overlays/s00_161.jpg) | 0.721 | -0.33 | (518, 402) | (-1, 6) | (-13, -4) |
| s00 | [193](../../calibration/overlays/s00_193.jpg) | 0.544 | -25.91 | (190, 485) | (11, 18) | (-7, 4) |
| s01 | [0](../../calibration/overlays/s01_000.jpg) | 0.718 | +22.54 | (310, 350) | (12, 18) | (-5, 2) |
| s01 | [12](../../calibration/overlays/s01_012.jpg) | 0.710 | -28.44 | (330, 380) | (6, 12) | (-10, -2) |
| s01 | [165](../../calibration/overlays/s01_165.jpg) | 0.429 | +7.88 | (258, 350) | (-3, 11) | (-13, 0) |
| s01 | [186](../../calibration/overlays/s01_186.jpg) | 0.461 | +2.46 | (358, 379) | (-8, 3) | (-14, -2) |
| s01 | [197](../../calibration/overlays/s01_197.jpg) | 0.452 | -16.16 | (332, 385) | (-14, 0) | — |

## 4. Measurement and limitations

I selected five views per session with a visible left hammer-head silhouette and usable foreground depth. Some close or oblique views lacked depth. These are selected diagnostics from two recordings, with correlated views and no independent test set.

- **RGB reference.** On each fixed row I selected the first orange pixel of the head using OpenCV HSV (H < 27, S > 95, V > 135) and a horizontal run of at least 16 pixels. [The script](../../scripts/check_registration.py) freezes these coordinates. Positive Δx points right, into the head. The scan measures horizontal error only. Motion blur and sloped contours affect the reference.
- **Overlay.** Compare valid adjacent samples horizontally and vertically in floating-point metres. Mark the nearer pixel for jumps above 4 mm. The 95th percentile of valid horizontal differences inside each foreground patch was 1 mm. Raising the display threshold to 6 mm reduced marked pixels in every panel. For example, s00 frame 32 fell from 37,550 to 12,719 raw pixels. The numeric scan uses a separate depth cutoff and stayed unchanged.
- **Depth reference.** Median raw Z over rows y−5 through y+5 and columns x+28 through x+41 estimates the foreground. Background uses x−32 through x−23. Require 55 valid samples per patch and a step of at least 25 mm to exclude weak contrasts. Use the same halfway depth for both scans. This approximates the surface cutoff in color Z and raw Z despite the small camera rotation and translation.
- **Intervals.** Within ±32 px, bracket a single far-to-near crossing by its adjacent valid samples. Reject spans above 16 px, a quarter of the scan width. Never fill zeros. Missing counts were one raw and two projected. The s00 frame 129 background had insufficient support. The projected s01 frame 197 crossing failed the scan criteria. These analysis settings are heuristics.
- **Interpretation.** Across eight pairs, five absolute midpoint offsets decreased and three increased. The worst projected midpoint was −8.5 px on s00 frame 161. All projected midpoints were at or left of the RGB edge. At 0.429 and 0.461 m, both paired midpoint errors increased. The two farthest views improved. Distance, pose and motion are confounded.
- **Uncertainty.** Midpoints summarize gaps and do not represent measured depth inside holes. Taking the smallest and largest absolute offsets allowed by each interval gives possible median ranges of 7.5–11.5 px raw and 0–8.5 px projected. These overlap even before accounting for RGB uncertainty. No physical localization tolerance was supplied.

**Next measurement.** Capture a stationary high-contrast depth step at measured distances across the image, with horizontal and vertical edges. Compare both axes against an application-specific error budget before using projected depth for grasping. The current recordings suffice for debugging registration.

## 5. Reproduce

Base revision `e12f540` plus the accompanying changes. Python 3.12.16, NumPy 2.5.4 and OpenCV 5.0.0. No random sampling. Run from the repository root with the original DB3 files and extracted sessions present.

```bash
python -m unittest discover -s tests
python scripts/check_registration.py --threshold-mm 6
python scripts/check_registration.py
```

Each run replaces the selected comparison outputs. The final command restores the 4 mm display. Add `--session s00` or `--session s01` to limit processing. Per-frame measurements and pixel counts are in [s00.csv](../../calibration/overlays/s00.csv) and [s01.csv](../../calibration/overlays/s01.csv).
