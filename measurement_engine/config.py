"""Loading the settings file.

All configuration lives in JSON; nothing in the code has to be edited to
change what the engine does. There are two files:

* **Your settings file**, one per job, named on the command line or passed to
  ``load_config()``. It says which garment, view, images and models to use,
  and may change any default.
* **``defaults.json``** inside the package, which holds every default value
  (see ``defaults.py``). A setting your file leaves out takes its value there.

Example settings file::

    {
      "garment": "trousers",
      "view": "front",
      "images": "C:/images/trousers_front",
      "detectors": {
        "crotch": {"task": "pose", "weights_path": "C:/models/crotch.pt"},
        "beltline": {"task": "segment", "lib": "rfdetr", "model_name": "RFDETRSegNano",
                     "weights_path": "C:/models/beltline.pth"}
      },
      "settings": {"hip_drop_px": 500}
    }

Settings
--------
garment (required)
    Which garment the images show, a key of ``garments.GARMENTS``:
    ``"trousers"``.
view (required)
    Which side of the garment the images show, e.g. ``"front"`` or ``"back"``.
    One file is for one view.
images (required)
    One image path, a list of paths, or a folder of images.
detectors (required)
    One entry per detector the garment uses. Each entry describes a detection
    engine object, with the detection engine's own setting names: ``task``
    (required), ``weights_path`` (required), ``lib``, ``model_name`` and
    ``model_kwargs``.
settings
    The garment's pixel distances to change, e.g. ``{"hip_drop_px": 500}``.
annotation
    The drawing values to change, e.g. ``{"max_width": 1024}``.
segment_thresh
    How strict the outline cut is (lower keeps more).
conf_threshold
    Detections the model is less sure about than this (0.0 to 1.0) are dropped.
device
    ``"auto"`` uses a CUDA GPU when one is available and the CPU otherwise.
    ``"cpu"`` or ``"cuda"`` forces one. It is used for every detector.
annotated_image
    Whether to draw the measurement lines and codes on a copy of each image.
save_results
    Whether to save the annotated image and a JSON file for each input image.
output_dir
    Where the saved files go. A relative path is relative to the folder the
    program is run from.

JSON has its own rules: no comments; ``true``, ``false`` and ``null`` in lower
case; and Windows paths written with ``/``, because a single ``\\`` is not
valid JSON.
"""

import json
import os

from .defaults import detector_defaults, garment_defaults, run_defaults
from .garments import GARMENTS

# These have no sensible default, so the settings file must give them.
REQUIRED = ("garment", "view", "images", "detectors")
DETECTOR_REQUIRED = ("task", "weights_path")

# Settings that change part of the garment's defaults; left out, nothing is changed.
GARMENT_OVERRIDES = {"settings": {}, "annotation": {}, "segment_thresh": None}


def load_config(path):
    """Read a settings file and return every setting, with defaults filled in.

    Args:
        path: The JSON settings file.

    Returns:
        A dictionary with one entry for every setting listed in the module
        description. ``settings`` and ``annotation`` hold the garment's full
        set of values (the defaults with your changes applied), and every
        entry of ``detectors`` has a value for each detector setting.

    Raises:
        FileNotFoundError: The settings file does not exist.
        ValueError: The file is not valid JSON, has a setting that is not
            allowed, lacks a required setting, or names a garment, view,
            detector, pixel distance or drawing value that does not exist.
    """
    if not path:
        raise ValueError("No settings file was given. Name one: measurement-engine my_config.json")
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")

    try:
        with open(path, "r", encoding="utf-8") as file:
            settings = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{path} is not valid JSON (line {error.lineno}): {error.msg}. "
            "Check for a missing comma or quote, and write Windows paths with / instead of \\."
        )

    if not isinstance(settings, dict):
        raise ValueError(f"{path} must contain one JSON object: {{ ... }}")

    allowed = {name: None for name in REQUIRED}
    allowed.update(GARMENT_OVERRIDES)
    allowed.update(run_defaults())

    unknown = [name for name in settings if name not in allowed]
    if unknown:
        raise ValueError(
            f"Unknown setting in {path}: {', '.join(unknown)}. "
            f"Allowed settings: {', '.join(allowed)}."
        )

    config = dict(allowed)
    config.update(settings)

    missing = [name for name in REQUIRED if not config[name]]
    if missing:
        raise ValueError(f"Missing setting in {path}: {', '.join(missing)}.")

    config["garment"] = str(config["garment"]).lower()
    garment_class = GARMENTS.get(config["garment"])
    if garment_class is None:
        raise ValueError(
            f"Unknown garment '{config['garment']}' in {path}. Use one of: {', '.join(GARMENTS)}."
        )

    config["view"] = str(config["view"]).lower()
    if config["view"] not in garment_class.VIEWS:
        raise ValueError(
            f"Unknown view '{config['view']}' for {config['garment']} in {path}. "
            f"Use one of: {', '.join(garment_class.VIEWS)}."
        )

    config["detectors"] = _check_detectors(config["detectors"], garment_class, path)

    defaults = garment_defaults(config["garment"])
    config["settings"] = _apply_changes("settings", defaults["settings"], config["settings"], path)
    config["annotation"] = _apply_changes(
        "annotation", defaults["annotation"], config["annotation"], path)
    if config["segment_thresh"] is None:
        config["segment_thresh"] = defaults["segment_thresh"]
    return config


def _check_detectors(detectors, garment_class, path):
    """Check the ``detectors`` section and fill in each entry's defaults."""
    if not isinstance(detectors, dict):
        raise ValueError(
            f'"detectors" in {path} must be an object with one entry per detector, '
            'e.g. {"crotch": {"task": "pose", "weights_path": "..."}}.'
        )

    usable = tuple(garment_class.REQUIRED_DETECTORS) + tuple(garment_class.OPTIONAL_DETECTORS)
    unknown = [name for name in detectors if name not in usable]
    if unknown:
        raise ValueError(
            f"Unknown detector in {path}: {', '.join(unknown)}. "
            f"{garment_class.NAME} uses: {', '.join(usable)}."
        )
    missing = [name for name in garment_class.REQUIRED_DETECTORS if name not in detectors]
    if missing:
        raise ValueError(
            f"Missing detector in {path}: {', '.join(missing)}. "
            f"{garment_class.NAME} needs: {', '.join(garment_class.REQUIRED_DETECTORS)}."
        )

    allowed = {name: None for name in DETECTOR_REQUIRED}
    allowed.update(detector_defaults())

    checked = {}
    for name, entry in detectors.items():
        if not isinstance(entry, dict):
            raise ValueError(f'The "{name}" detector in {path} must be an object: {{ ... }}')

        unknown = [key for key in entry if key not in allowed]
        if unknown:
            raise ValueError(
                f'Unknown setting in the "{name}" detector in {path}: {", ".join(unknown)}. '
                f"Allowed settings: {', '.join(allowed)}."
            )

        detector = dict(allowed)
        detector.update(entry)

        missing = [key for key in DETECTOR_REQUIRED if not detector[key]]
        if missing:
            raise ValueError(
                f'Missing setting in the "{name}" detector in {path}: {", ".join(missing)}.'
            )
        if not isinstance(detector["model_kwargs"], dict):
            raise ValueError(
                f'"model_kwargs" in the "{name}" detector in {path} must be an object, '
                'e.g. {"resolution": 312}.'
            )
        checked[name] = detector
    return checked


def _apply_changes(section, defaults, changes, path):
    """Return a garment's default values with the settings file's changes applied."""
    if not isinstance(changes, dict):
        raise ValueError(f'"{section}" in {path} must be an object: {{ ... }}')

    unknown = [name for name in changes if name not in defaults]
    if unknown:
        raise ValueError(
            f'Unknown name in "{section}" in {path}: {", ".join(unknown)}. '
            f"Allowed: {', '.join(defaults)}."
        )
    return {**defaults, **changes}
