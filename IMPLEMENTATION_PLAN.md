# Measurement Engine: implementation plan (trousers first)

## Context

The scanner app finds measurement points on a garment and draws them on the image. Today
that logic is locked inside the app: it loads models itself and needs the app's config,
calibration and operator settings.

We want the same job as a small, separate Python package, the **measurement engine**. It
sits next to the **detection engine** and uses it for every model call. It takes a frame,
gets keypoints and masks from the detection engine, works out the measurement points with
the toolkit in `tools/`, draws them on the image and returns the result.

Decisions already made by you:

- Output is the keypoints and the annotated image. No values in mm, cm or inch.
- Distances that place a line (hip drop, knee drop, and so on) are given in **pixels**.
- You create the detection engine objects and pass them in.
- **Trousers only** for now. The detection engine is not changed.
- Labels on the image are the scanner app's codes (D120, D100, ...).
- It is a pip-installable package, abstract so new garments are easy to add, with each
  part doing one job (Separation of Concerns).
- **All configuration lives in JSON, none in code.** Your settings file says which
  garment, view, images and models to use. Every default value (pixel distances,
  confidence, drawing sizes, output folder) is in `defaults.json` inside the package.
  The same settings file drives both the command and your own Python code.

## 1. Folder structure

```
measurement-engine/
├── pyproject.toml
├── README.md
├── diagram.png
├── examples/
│   ├── trousers_example.py
│   ├── trousers_front.json
│   └── trousers_back.json
├── tests/
│   ├── fakes.py                     fake detectors and a drawn trouser shape
│   ├── test_base_garment.py
│   ├── test_trousers.py
│   ├── test_annotation.py
│   └── test_config.py
└── measurement_engine/              the installed package
    ├── __init__.py                  public names: load_config, build_garment, MeasurementResult, Trousers
    ├── __main__.py                  program entry point: runs from a JSON file
    ├── config.py                    loads and checks the JSON file
    ├── defaults.json                every default value
    ├── defaults.py                  reads defaults.json
    ├── builder.py                   builds the detectors and the garment from the settings
    ├── result.py                    MeasurementResult
    ├── detections.py                reading detection engine results
    ├── logger.py                    get_logger (standard Python logging)
    ├── geometry.py                  pixel-space helpers shared by all garments
    ├── annotation.py                keypoints -> annotated image
    ├── output.py                    save the image and a JSON file
    ├── garments/
    │   ├── __init__.py              GARMENTS registry
    │   ├── base.py                  BaseGarment (abstract)
    │   └── trousers.py              Trousers
    ├── assets/
    │   └── tx_logo.jpg              watermark logo
    └── tools/                       your toolkit, moved here from the project root
```

## 2. What each part does

| File | One job | Does not know about |
|---|---|---|
| `garments/base.py` | The fixed steps every garment follows | any one garment |
| `garments/trousers.py` | Trouser rules: which detections to ask for, how to turn them into points, which codes exist | drawing, files, model libraries |
| `geometry.py` | Small pixel-space helpers reused across garments | garments, models |
| `detections.py` | Pick the best detection or mask from a detection engine result; prepare a crop (CLAHE) | garments |
| `tools/` | Your toolkit: silhouette, corners, ray casts, cropping, drawing | garments |
| `annotation.py` | Draw the points and labels on the image | how points were found |
| `output.py` | Collect image files, save results to disk | everything else |
| `result.py` | Hold the output | everything else |
| `config.py` | Read the JSON file, check it, fill in defaults | garments' inner logic, drawing |
| `__main__.py` | Join the parts: config -> detectors -> garment -> output | how any part works inside |

## 3. The parts in detail

### 3.1 `result.py`: `MeasurementResult`

A dataclass, like `Detection` in the detection engine.

- `garment`: `"trousers"`
- `view`: `"front"` or `"back"`
- `keypoints`: code -> list of `(x, y)` points in frame pixels (for example `"D120": [(x1, y1), (x2, y2)]`)
- `landmarks`: named helper points (`t1`, `c4`, `b1`, ...), useful for checking
- `annotated_image`: BGR image, or `None` when not asked for

### 3.2 `garments/base.py`: `BaseGarment`

Abstract class. Each garment sets:

- `NAME`
- `VIEWS`: the views it supports
- `REQUIRED_DETECTORS`: the detector names it needs
- `OPTIONAL_DETECTORS`: detectors it uses when they are given

The pixel distances, the silhouette threshold, the confidence and the drawing sizes are
not class attributes: they are read from `defaults.json`.

`__init__(detectors, settings=None, annotation=None, segment_thresh=None,
conf_threshold=None)` takes a name -> detector
dictionary. Each garment class takes its detectors as `<name>_detector` arguments and
passes them on, and `from_detectors()` builds any garment from such a dictionary (the
JSON program uses it). It checks that every required
detector was passed and has a `detect()` method. A missing one gives a clear error.

`detect_keypoints(image_frame, annotated_image=True, view="front")` is the same for every
garment (this is the method in your diagram, plus `view`):

1. Read the frame (a path or a BGR array, same as the detection engine).
2. Check the view is allowed.
3. Cut the silhouette with `tools.image_processor.segmentor`.
4. Call the garment's own `_find_keypoints(frame, mask, bbox, contour, view)`.
5. If `annotated_image` is true, call `annotation.annotate(...)`.
6. Return a `MeasurementResult`.

A garment subclass writes only `_find_keypoints`. `close()` and `with` support release the
detectors, as in the detection engine.

### 3.3 `garments/trousers.py`: `Trousers`

The trouser pixel distances live in `defaults.json` under `garments.trousers.settings`.
They replace the scanner app's mm values (`hip_drop_mm`, `knee_drop_mm`, ...):

| Setting | Used by | Scanner app value it replaces |
|---|---|---|
| `waist_drop_px` | D120 | 0 mm |
| `high_hip_drop_px` | D130 | 100 mm |
| `hip_drop_px` | D140 | 200 mm |
| `thigh_drop_px` | D160 | 1 inch below crotch |
| `mid_thigh_drop_px` | D170 | 7 inches below crotch |
| `knee_drop_px` | D180 | 340 mm along the inseam |
| `hem_lift_px` | D100 | 5 mm |

Defaults are 0, 308, 616, 78, 548, 1047 and 15 pixels, in the table's order. They come
from the scale of the trouser test images (1 mm is about 3.08 pixels) and are
listed in the README. You change them for your camera.

`Trousers(crotch_detector, beltline_detector=None, **options)`

- `crotch_detector`: a detection engine `PoseDetection`
- `beltline_detector`: a detection engine `ObjectSegmentation`. Optional, as in the
  scanner app: without it D206 is left out and the hip lines drop from the waist top.
  The back view does not use it.

Front view steps (ported from `scanner-app/measure/trouser_measure.py`, `measure_front`):

1. Waist corners `t1`, `t3` and mid `t2`: `tools.image_processor.detect_corner_points`,
   `tools.mask_analyzer.find_centroid`, `find_point_at_angle`,
   `tools.coordinate_analyzer.nearest_bisection_search`.
2. Hem corners `b1`, `b2` and the leg direction: the leg-shape search from
   `_find_hem_corners`.
3. Crotch points `c4`, `c5`: crop with `tools.roi_cropper.trouser_waist_roi`, apply CLAHE
   (as the scanner app does), call `crotch_detector.detect(roi)`, take the most confident
   result, read its two keypoints (or the box top and bottom if there are none), and add
   the crop origin.
4. Beltline mask: call `beltline_detector.detect(frame)`, take the most confident mask,
   then its bottom-left, bottom-middle and bottom-right points.
5. Hip V points for D130 and D140: drop the three beltline points down the waist-to-crotch
   direction by the pixel settings, then walk to the garment edge.
6. Thigh, knee and lifted hem points using the pixel settings.
7. Build the code -> points table: D120, D100, D110, D130, D140, D090, D206, D160, D170,
   D180, D150.

Back view: waist corners, crotch points, then D190.

If a detection is missing, the codes that need it are skipped and a warning is logged. The
rest are still returned, as in the scanner app.

### 3.4 `geometry.py`

Pixel-space versions of helpers the scanner app has inside `TrouserMeasure`, kept general
so later garments reuse them:

- clamp a point to the image
- nearest edge point (wraps `tools.mask_analyzer.find_closest_boundary_point`)
- edge point level with a point (from `_edge_point_at_level`)
- far edge along an angle (from `_find_far_boundary_along_angle`)
- walk along the outline for a pixel distance (from `_walk_contour_for_distance`)
- midpoint, unit direction between two points

The scanner app converts pixel -> mm -> pixel inside these. Here they work in pixels
only, so that conversion is removed and nothing else changes.

### 3.5 `annotation.py`

`annotate(frame, keypoints, max_width=768, watermark=True, style=None)`:

- shrink with `tools.downscale_for_annotation`, scale points with `tools.scale_point`
- draw with `tools.Annotation.draw_measurement_paths` (pairs and V shapes, one label each)
- add the logo with `tools.watermark.add_watermark`

The label on each line is the code itself.

### 3.6 `output.py`

- `collect_images(images)` turns one path, a list of paths, or a folder into a list of
  image files (same rules as the detection engine: `.jpg`, `.jpeg`, `.png`, `.bmp`,
  `.tif`, `.tiff`, `.webp`, in name order, sub-folders not searched).
- `save_results(image_name, result, output_dir)` writes `<image>_<view>_annotated.jpg` and
  `<image>_<view>_keypoints.json`.

From Python code this is optional; the engine itself only returns the result.

### 3.7 JSON configuration (`config.py`, `defaults.json`, `defaults.py`, `builder.py`, `__main__.py`)

Two JSON files hold all configuration:

- **Your settings file**, one per job: garment, view, images, models, and any default
  you want to change.
- **`defaults.json`** in the package: every default value, in three parts. `run` has the
  run defaults, `detector` the defaults of one detector entry, and `garments` one part
  per garment with its `segment_thresh`, `settings` (pixel distances) and `annotation`
  (`max_width`, `watermark`, `label_text_size`, `fixed_tip_size`, `arrow_thickness`).

A settings file with every setting written out, for trousers:

```json
{
  "garment": "trousers",
  "view": "front",
  "images": "C:/images/trousers_front",
  "detectors": {
    "crotch": {
      "task": "pose",
      "lib": "yolo",
      "weights_path": "C:/models/crotch.pt"
    },
    "beltline": {
      "task": "segment",
      "lib": "rfdetr",
      "model_name": "RFDETRSegNano",
      "weights_path": "C:/models/beltline.pth"
    }
  },
  "settings": {
    "waist_drop_px": 0,
    "high_hip_drop_px": 308,
    "hip_drop_px": 616,
    "thigh_drop_px": 78,
    "mid_thigh_drop_px": 548,
    "knee_drop_px": 1047,
    "hem_lift_px": 15
  },
  "conf_threshold": 0.5,
  "device": "auto",
  "annotated_image": true,
  "save_results": true,
  "output_dir": "results"
}
```

(These pixel numbers are the built-in defaults.)

| Setting | Required | Default | Meaning |
|---|---|---|---|
| `garment` | yes | | Which garment: `"trousers"` (a key of the `GARMENTS` registry) |
| `view` | yes | | Which side the images show: `"front"` or `"back"` |
| `images` | yes | | One image, a list of images, or a folder |
| `detectors` | yes | | One entry per detector the garment needs. Each entry uses the detection engine's own setting names: `task`, `weights_path`, `lib`, `model_name`, `model_kwargs` |
| `settings` | no | from `defaults.json` | Pixel distances to change |
| `annotation` | no | from `defaults.json` | Drawing values to change |
| `segment_thresh` | no | from `defaults.json` | How strict the outline cut is |
| `conf_threshold` | no | `0.5` | Detections below this are dropped |
| `device` | no | `"auto"` | `"auto"`, `"cpu"` or `"cuda"`, passed to every detector |
| `annotated_image` | no | `true` | Whether to draw the annotated image |
| `save_results` | no | `true` | Whether to save the image and JSON files |
| `output_dir` | no | `"results"` | Where saved files go |

One file is for one garment and one view. Front and back images go in two files (or two
folders with two files).

`config.py`:

- loads the file and gives a one-line error for: file not found, bad JSON (with the line
  number), an unknown setting, a missing required setting, an unknown garment or view, a
  detector the garment needs but the file does not list, an unknown name in `settings`
- fills in the defaults from `defaults.json` (through `defaults.py`); a settings file
  must be named, there is no built-in one

`builder.py` creates the detection engine objects from the `detectors` section and
hands them to the garment class (`build_garment(config)`). Both the command and your
own Python code use it.

`__main__.py` (the only place that joins the parts):

1. Load the config.
2. Build each detection engine object from its `detectors` entry
   (`task` picks `ObjectDetection`, `ObjectSegmentation` or `PoseDetection`).
3. Look up the garment class in `GARMENTS` and create it with those objects and the
   settings. The garment class itself still only receives ready objects.
4. For each image: call `detect_keypoints()`, print a short table of the codes found,
   save the results.
5. Close the detectors at the end. An unreadable image is skipped and the run continues.

Run it with:

```powershell
measurement-engine my_config.json
python -m measurement_engine my_config.json     # the same thing
```

### 3.8 Toolkit (`tools/`) changes

Move the folder into the package and make these small fixes only:

- `from core.shared.logger import get_logger` -> `from ..logger import get_logger`
  (in `image_processing.py`, `mask_analysis.py`, `annotate.py`, `watermark.py`,
  `ai_predictions.py`)
- `from core.tools.coordinate_analysis import ...` -> relative import (in `annotate.py`)
- `watermark.py`: default logo path points to the packaged `assets/tx_logo.jpg`
  (copied from `scanner-app/frontend/static/images/tx_logo.jpg`)
- delete the `__pycache__` folder

`ai_predictions.py` stays in the toolkit but is not imported for trousers. Its model
loading is replaced by the detection engine. Its seam-tracing logic will be needed for
T-shirts later.

### 3.9 `pyproject.toml`

- name `measurement-engine`, version `0.1.0`, Python 3.10 or newer
- depends on: `detection-engine`, `opencv-python`, `numpy`, `scipy`
- ships `assets/*` and `*.json` with the code
- creates the `measurement-engine` command (`measurement_engine.__main__:main`)

## 4. How you will use it

**With a JSON file (no code):**

```powershell
measurement-engine trousers_front.json
```

It prints the codes found for each image and saves an annotated image and a JSON file per
image into `output_dir`.

**From Python code** (the same settings file, nothing configured in the script):

```python
from measurement_engine import build_garment, load_config

config = load_config("trousers_front.json")

with build_garment(config) as trousers:
    result = trousers.detect_keypoints("trouser_front.jpg", view=config["view"])

result.keypoints["D120"]      # two points
result.annotated_image        # image with the lines and codes drawn
```

## 5. Adding a new garment later

1. Add `garments/tshirts.py` with a class that extends `BaseGarment` and writes
   `_find_keypoints`.
2. Add one line to the `GARMENTS` registry in `garments/__init__.py`.
3. Add the garment's default values to `defaults.json`.

No other file changes.

## 6. Build order

1. Package skeleton: `pyproject.toml`, `measurement_engine/`, `logger.py`, `result.py`.
2. Move `tools/` in and fix its imports and the logo path.
3. `geometry.py`.
4. `garments/base.py`.
5. `garments/trousers.py`.
6. `annotation.py`, `output.py`.
7. `config.py`, `defaults.json`, `defaults.py`, `builder.py`, `__main__.py`.
8. Tests, example script, README.

## 7. How it will be checked

1. **Unit tests, no model weights needed** (`pytest`): fake detectors return fixed
   `Detection` objects on a drawn trouser shape. Checks: every code is present for front
   and back, points lie on the shape, a missing detector gives a clear error, a missing
   detection skips only its codes, `annotated_image=False` returns no image.
   Config tests: a good file loads with defaults filled in, and each mistake listed in
   3.7 gives its one-line error.
2. **Install check:** `pip install -e .` then `import measurement_engine` from another
   folder, and `measurement-engine --help` runs.
3. **Real run:** install the detection engine wheel
   (`detection-engine/dist/detection_engine-0.1.0-py3-none-any.whl`), then run
   `examples/trousers_example.py` with the real weights
   (`scanner-app/models/models_crotch/version_4.0/last.pt`,
   `scanner-app/models/models_beltline/version_1.0/last.pth`) on
   `scanner-app/tests/test_data/trouser/preprocessed_image_front.jpg` and `..._back.jpg`.
   Run the same two images again through `measurement-engine <config>.json` and confirm
   the saved files match. Open the annotated images and check each line sits where the scanner app draws it.
4. **Beltline model name:** the scanner app config says "nano" but gives no network
   size. The real run confirms that `RFDETRSegNano` loads these weights. If it does not, I
   report the exact setting needed instead of guessing.

## 8. Status

Built and checked on 2026-10-12:

- 55 unit tests pass (`python -m pytest`).
- The package installs, and `measurement-engine --help` runs.
- The real run with the scanner app's crotch and beltline weights finds all 11 front
  codes and D190 on the back test image. The JSON command gives the same keypoints as
  the Python call.
- `RFDETRSegNano` loads the beltline weights with no extra settings.
- After moving all configuration to JSON, the real run gives the same keypoints as before.

## 9. Not in this plan

- T-shirts, jackets, panties, polo.
- Any change to the detection engine.
- Real-unit values, camera calibration, garment config files.
