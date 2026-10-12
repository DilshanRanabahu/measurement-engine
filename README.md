# Measurement Engine

Finds the **measurement keypoints** of a garment and draws them on the image.

It works with the **Detection Engine**: the detection engine runs the AI models
(keypoints, segmentation), and the measurement engine turns their results into
measurement lines and an annotated image.

| Garment | Views | Models it uses |
|---|---|---|
| Trousers | `front`, `back` | crotch (keypoints), beltline (segmentation) |

More garments can be added without changing the rest of the package; see
[Adding a new garment](#adding-a-new-garment).

---

## Install

Install PyTorch and the Detection Engine first, then this package.

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install detection_engine-0.1.0-py3-none-any.whl
pip install .
```

For development, use `pip install -e .` so code changes take effect without
reinstalling. To build a wheel file to share: `pip wheel . --no-deps -w dist`.

---

## Configuration: everything is in JSON

**No setting is written in the code.** There are two JSON files:

| File | What it holds | Who edits it |
|---|---|---|
| **Your settings file** (one per job, any name) | Which garment, view, images and models to use, plus any default you want to change | You |
| **`measurement_engine/defaults.json`** | Every default value: pixel distances, confidence, drawing sizes, output folder | Only to change a default for everyone |

A setting your file leaves out takes its value from `defaults.json`.

---

## Quick start

1. Write a settings file, for example `trousers_front.json`:

   ```json
   {
     "garment": "trousers",
     "view": "front",
     "images": "C:/images/trousers_front",
     "detectors": {
       "crotch": {
         "task": "pose",
         "weights_path": "C:/models/crotch.pt"
       },
       "beltline": {
         "task": "segment",
         "lib": "rfdetr",
         "model_name": "RFDETRSegNano",
         "weights_path": "C:/models/beltline.pth"
       }
     }
   }
   ```

2. Run the engine with it:

   ```powershell
   measurement-engine trousers_front.json
   ```

It prints the codes found in each image, and saves an annotated image and a
JSON file per image into the `results` folder.
`python -m measurement_engine trousers_front.json` does the same thing.

### From your own Python code

The same settings file drives it; nothing is configured in the script.

```python
from measurement_engine import build_garment, load_config

config = load_config("trousers_front.json")

with build_garment(config) as trousers:
    result = trousers.detect_keypoints("C:/images/front.jpg", view=config["view"])

print(result.keypoints["D120"])     # [(299, 92), (1280, 91)]
result.annotated_image              # the image with the lines and codes drawn on it
```

`build_garment` loads the models with the detection engine and hands them to
the garment class. The `with` block releases their memory when you are done.
A full example is in [examples/trousers_example.py](examples/trousers_example.py).

---

## Giving it images

In the settings file, `images` can be one image, a list of images, or a folder:

```json
"images": "C:/images/front.jpg"
"images": ["C:/images/a.jpg", "C:/images/b.jpg"]
"images": "C:/images/trousers_front"
```

From a folder, every `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff` and `.webp`
file is taken, in name order. Sub-folders are not searched.

From code, `detect_keypoints()` takes one image per call, as a file path or as
an image in memory (a NumPy array in BGR order, as `cv2.imread` or a camera
gives it).

Two rules for the images:

- **One view per image.** A settings file is for one view. Front and back
  images go in two files.
- **The garment must lie flat on a plain background**, as in the scanner app's
  prepared frames. The engine finds the garment's outline by its contrast with
  the background.

---

## Settings file reference

| Setting | Required | Meaning |
|---|---|---|
| `garment` | **yes** | Which garment: `"trousers"` |
| `view` | **yes** | Which side the images show: `"front"` or `"back"` |
| `images` | **yes** | One image, a list of images, or a folder |
| `detectors` | **yes** | One entry per detector the garment uses (see below) |
| `settings` | no | Pixel distances to change, e.g. `{"hip_drop_px": 500}` |
| `annotation` | no | Drawing values to change, e.g. `{"max_width": 1024}` |
| `segment_thresh` | no | How strict the outline cut is (lower keeps more) |
| `conf_threshold` | no | Detections the model is less sure about than this are dropped |
| `device` | no | `"auto"`, `"cpu"` or `"cuda"`, used for every detector |
| `annotated_image` | no | Whether to draw the annotated image |
| `save_results` | no | Whether to save the image and JSON files |
| `output_dir` | no | Where saved files go |

Each entry under `detectors` describes one detection engine object, using the
detection engine's own setting names:

| Setting | Required | Meaning |
|---|---|---|
| `task` | **yes** | `"detect"`, `"segment"` or `"pose"` |
| `weights_path` | **yes** | The model weights file (`.pt` / `.pth`) |
| `lib` | no | `"yolo"` or `"rfdetr"` |
| `model_name` | for RF-DETR | The exact model, e.g. `"RFDETRSegNano"` |
| `model_kwargs` | no | Extra settings passed straight to the model |

A mistake in the file gives a one-line error that names the file and what is
wrong. In JSON, write Windows paths with `/`, and use lower-case `true`,
`false` and `null`.

Working examples are in [examples/](examples/): `trousers_front.json` and
`trousers_back.json`.

## Default values (`defaults.json`)

```json
{
  "run": {
    "conf_threshold": 0.5,
    "device": "auto",
    "annotated_image": true,
    "save_results": true,
    "output_dir": "results"
  },
  "detector": {
    "lib": "yolo",
    "model_name": null,
    "model_kwargs": {}
  },
  "garments": {
    "trousers": {
      "segment_thresh": 2.0,
      "settings": {
        "waist_drop_px": 0,
        "high_hip_drop_px": 308,
        "hip_drop_px": 616,
        "thigh_drop_px": 78,
        "mid_thigh_drop_px": 548,
        "knee_drop_px": 1047,
        "hem_lift_px": 15
      },
      "annotation": {
        "max_width": 768,
        "watermark": true,
        "label_text_size": 0.75,
        "fixed_tip_size": 11,
        "arrow_thickness": 3
      }
    }
  }
}
```

- `run` holds the defaults of the run settings.
- `detector` holds the defaults of one `detectors` entry.
- `garments` has one part per garment: its outline threshold, its pixel
  distances (`settings`) and how its annotated image is drawn (`annotation`).

---

## Reading the result

`detect_keypoints()` returns a `MeasurementResult`.

| Field | Meaning |
|---|---|
| `garment` | `"trousers"` |
| `view` | `"front"` or `"back"` |
| `keypoints` | One entry per code found: code -> list of `(x, y)` points in image pixels. Two points are a straight line, three are a V |
| `landmarks` | The named helper points the keypoints were built from (`t1`, `c4`, ...); `None` if not found |
| `annotated_image` | The image with the lines and codes drawn on it (BGR array); `None` when it was not asked for |

A code is left out of `keypoints` when a point it needs could not be found. The
other codes are still returned, and a warning says what was skipped.

The annotated image is a preview (`annotation.max_width` pixels wide at most).
The keypoints are always in the pixels of the full-size input image.

Saved files are named after the input image and the view:
`<image>_<view>_annotated.jpg` and `<image>_<view>_keypoints.json`.

---

## Trousers

### Models

| Detector name | `task` | What it gives | Needed |
|---|---|---|---|
| `crotch` | `pose` | The top and bottom of the zip fly | yes |
| `beltline` | `segment` | The waistband mask | no, front view only |

Without the beltline detector, D206 is left out and the hip lines D130 and D140
drop from the top of the waistband, so they sit a waistband's height too high.

### Codes

The codes are the same as in the scanner app.

| View | Code | Line |
|---|---|---|
| front | D120 | Waist width |
| front | D206 | Waistband bottom (V) |
| front | D130 | High hip (V) |
| front | D140 | Hip (V) |
| front | D110 | Front rise: fly bottom to fly top |
| front | D090 | Thigh width at the crotch |
| front | D160 | Thigh width, upper |
| front | D170 | Thigh width, middle |
| front | D180 | Knee width |
| front | D150 | Inseam: fly bottom to the hem |
| front | D100 | Leg opening |
| back | D190 | Back rise |

### Pixel distances

Some lines sit a set distance from a landmark. These distances are in **pixels**.
Change them in your settings file under `"settings"`.

| Setting | Code | Meaning |
|---|---|---|
| `waist_drop_px` | D120 | How far below the waistband top the waist is taken |
| `high_hip_drop_px` | D130 | How far below the waistband bottom |
| `hip_drop_px` | D140 | How far below the waistband bottom |
| `thigh_drop_px` | D160 | How far below the crotch, toward the hem |
| `mid_thigh_drop_px` | D170 | How far below the crotch, toward the hem |
| `knee_drop_px` | D180 | How far down the inner leg from the crotch, along the garment edge |
| `hem_lift_px` | D100 | How far above the hem edge the leg opening is taken |

The default values suit an image where **1 mm is about 3.08 pixels** (the
scanner app's trouser test images, 1638 x 3343). They match the scanner app's
100 mm, 200 mm, 1 inch, 7 inches, 340 mm and 5 mm. For another camera or image
size, multiply the distance you want in millimetres by your own
pixels-per-millimetre:

```json
"settings": { "hip_drop_px": 500, "knee_drop_px": 900 }
```

---

## Architecture

The two blue classes are the heart of the package: `BaseGarment` holds the steps
every garment follows, and `Trousers` is the first garment. The detection engine
objects are passed in, and every garment returns the same `MeasurementResult`.

<img src="diagram.png" width="900" alt="Class diagram of the Measurement Engine">

How to read the lines:

- A solid line with a hollow arrow means "is a kind of": `Trousers` is a kind of
  `BaseGarment`. The dashed version marks `Tshirts` and `Jackets`, which are not
  built yet and show where new garments plug in.
- A hollow diamond means "is given": the detection engine objects are created
  outside and passed to `Trousers`.
- A dashed arrow means "uses" or "creates".

The files:

```
measurement_engine/
├── __init__.py        public names: load_config, build_garment, MeasurementResult, Trousers
├── __main__.py        program entry point: runs from a settings file
├── config.py          loads and checks the settings file
├── defaults.json      every default value
├── defaults.py        reads defaults.json
├── builder.py         builds the detectors and the garment from the settings
├── result.py          MeasurementResult, the result format
├── garments/
│   ├── __init__.py    the GARMENTS registry
│   ├── base.py        BaseGarment: the steps every garment follows
│   └── trousers.py    Trousers
├── detections.py      reading detection engine results
├── geometry.py        pixel-space helpers shared by every garment
├── annotation.py      drawing the keypoints on the image
├── output.py          printing and saving results
├── assets/            the watermark logo
└── tools/             the toolkit: outline, corners, cropping, drawing
```

Each part has one job:

| Part | Its job | Does not know about |
|---|---|---|
| Detection engine objects | Run the models | garments, geometry |
| `config.py`, `defaults.py` | Read the JSON files | how keypoints are found |
| `builder.py` | Create the detectors and the garment from the settings | how they work inside |
| `BaseGarment` | The fixed steps every garment follows | any one garment |
| `Trousers` | Trouser rules: which detections to ask for, how to turn them into points | drawing, files, model libraries |
| `detections.py`, `geometry.py`, `tools/` | Reusable helpers | garments |
| `annotation.py` | Draw the points and labels | how the points were found |
| `output.py` | Print and save results | how keypoints are found |
| `__main__.py` | Join the parts for a run | how any part works inside |

How one image runs:

1. `BaseGarment.detect_keypoints()` reads the image and cuts the garment's
   outline with the toolkit.
2. The garment class finds its landmarks: some from the outline, some by
   calling `detect()` on the detection engine objects.
3. It builds the code -> points table.
4. `annotation.annotate()` draws it, if asked.
5. A `MeasurementResult` is returned.

## Adding a new garment

Three edits. No other file changes.

**1. Add a file in `garments/`**, e.g. `tshirts.py`:

```python
from .base import BaseGarment


class Tshirts(BaseGarment):
    """Finds the measurement keypoints of t-shirts."""

    NAME = "tshirts"
    VIEWS = ("front", "back", "sleeve")
    REQUIRED_DETECTORS = ("collar", "seam")

    def __init__(self, collar_detector, seam_detector, **options):
        super().__init__({"collar": collar_detector, "seam": seam_detector}, **options)

    def _find_keypoints(self, frame, mask, bbox, contour, view):
        """Return (keypoints, landmarks) for one view."""
        ...
```

Take each detector as a `<name>_detector` argument, so the settings file can
build the class. Read pixel distances from `self.settings["..."]`.

**2. Register it in `garments/__init__.py`:**

```python
GARMENTS = {
    "trousers": Trousers,
    "tshirts": Tshirts,
}
```

**3. Add its default values to `defaults.json`** under `garments`:

```json
"tshirts": {
  "segment_thresh": 2.5,
  "settings": { "chest_drop_px": 31 },
  "annotation": { "max_width": 768, "watermark": true, "label_text_size": 0.7,
                  "fixed_tip_size": 10, "arrow_thickness": 3 }
}
```

Users can then set `"garment": "tshirts"`.

---

## Tests

```powershell
python -m pytest
```

The tests use a drawn pair of trousers and fake detectors, so they need no
model weights and no detection engine.

## Notes

- The engine returns pixel keypoints and an annotated image. It does not return
  distances in mm, cm or inches, and needs no camera calibration.
- What stays in the code is the method, not configuration: which codes a garment
  has, which landmarks build them, and the fixed steps of the outline and hem
  search.
- The toolkit file `tools/ai_predictions.py` is kept for the garments to come
  (its seam-tracing logic) but is not used for trousers; the detection engine
  runs the models instead.
- The full plan is in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).
