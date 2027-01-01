# White controller dataset

The owner identified the object as a **white PlayStation 4 DualShock 4**. The hardware revision is unknown. The controller is a surrogate for testing the perception pipeline. Hammer-specific accuracy and grasp geometry require separate evidence.

## Capture inventory

The [recording plan](../../configs/white_controller.csv) records visible scene conditions inferred from sampled frames. No measured object distances or exposure settings were recorded in this inventory. Seven separate files do not establish seven independent environments.

| Recording | Split | Target / empty frames | Visible conditions |
|---|---|---:|---|
| p01 | Train | 93 / 5 | Tile, floor, rug and tabletop. Handheld views, motion and partial crops. |
| p02 | Train | 112 / 0 | Reflective wood table. Screen and window glare, low angles, close crops. |
| p03 | Train | 129 / 0 | Wood table with can, glasses, bottle and remote. Rotations and clutter. |
| n01 | Train | 0 / 51 | Table, rug and reflective tile with no target. |
| n02 | Train | 0 / 95 | Table with white objects, bottles, cable and reflections. |
| p04 | Validation | 43 / 0 | Red patterned fabric. Front views at varying apparent sizes. |
| n03 | Validation | 0 / 39 | Red patterned fabric without the controller. |

The [manifest](../../datasets/white_controller/experiments/planned/manifest.csv) maps all 567 images to unique source pixels. The locally generated `quality.csv` beside the manifest counts actual labels per session. Training has 334 positives and 151 backgrounds. Validation has 43 positives and 39 backgrounds. No recording or exact image digest crosses partitions. Both validation recordings have already informed model selection.

## Annotation review

All 567 annotations received AI review. The owner subsequently confirmed four cropped views. The normalized YOLO labels agree with the saved review export. This verifies conversion and coverage. It cannot determine whether each object was identified correctly.

The [second visual review](reviews/flag_review.csv) covers all 26 previously flagged training frames. It recommends retaining 17 visible boxes and five empty labels. The owner approved the four remaining positive labels below without changes.

| Approved image | Original review question |
|---|---|
| [p01 019](../../datasets/white_controller/images/p01__000019.png) | Is the blurred shape behind the cable identifiable as a controller grip? |
| [p02 054](../../datasets/white_controller/images/p02__000054.png) | Does the close crop show enough of the shell to distinguish it from another white object? |
| [p02 055](../../datasets/white_controller/images/p02__000055.png) | Is the seam enough to identify the grip? |
| [p02 056](../../datasets/white_controller/images/p02__000056.png) | Does the backlit silhouette establish the target class? |

## Prospective final evaluation

The following sessions are **uncollected**. Their names are placeholders and have no effect on training. Keep both outside development. Use a new outdoor location with no overlap with the indoor sessions. Record the actual site, lighting, surface, measured distances and object orientation during acquisition.

- **p05** — Record the same controller at several distances and orientations, including partial occlusion and changes in illumination.
- **n04** — Remove the controller. Record the same environment with comparable camera motion, white distractors, glare and shadows.
- Keep the originals separate. Freeze the checkpoint, decision thresholds and frame selection policy before inspecting predictions. Annotate independently of the detector. Use both sessions together once for final evaluation.
- Once captured, add `white-controller/p05.db3` (positive) and `white-controller/n04.db3` (negative) to the recording plan for a fresh dataset. Assign both `split=test` and the same new environment ID, such as `unseen_outdoor_site_01`.

## Reproduce the current inventory

```bash
python scripts/build_manifest.py datasets/white_controller --plan configs/white_controller.csv --frames image_processing/frames/white_controller --output datasets/white_controller/experiments
```

The builder checks exact image coverage, labels, submitted review consistency when available, and separation across partitions. It does not run inference or train a model.
