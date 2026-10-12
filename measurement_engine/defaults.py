"""The built-in default values, read from ``defaults.json``.

No default value is written in the code. Every value the engine falls back to
when a settings file leaves it out is in ``defaults.json`` next to this
module, in three parts:

``run``
    Defaults for a run: ``conf_threshold``, ``device``, ``annotated_image``,
    ``save_results``, ``output_dir``.
``detector``
    Defaults for one entry of ``detectors``: ``lib``, ``model_name``,
    ``model_kwargs``.
``garments``
    One part per garment, each with:

    * ``segment_thresh``: how strict the outline cut is (lower keeps more).
    * ``settings``: the pixel distances that place the lines which sit a set
      way from a landmark.
    * ``annotation``: how the annotated image is drawn (``max_width``,
      ``watermark``, ``label_text_size``, ``fixed_tip_size``,
      ``arrow_thickness``).

A new garment needs its own part under ``garments``.
"""

import copy
import json
import os

DEFAULTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "defaults.json")

_cache = None


def load_defaults():
    """Return a copy of everything in ``defaults.json``."""
    global _cache
    if _cache is None:
        with open(DEFAULTS_FILE, "r", encoding="utf-8") as file:
            _cache = json.load(file)
    return copy.deepcopy(_cache)


def run_defaults():
    """Return the default values of a run."""
    return load_defaults()["run"]


def detector_defaults():
    """Return the default values of one detector entry."""
    return load_defaults()["detector"]


def garment_defaults(name):
    """Return one garment's defaults: ``segment_thresh``, ``settings``, ``annotation``.

    Raises:
        ValueError: ``defaults.json`` has no part for this garment.
    """
    garments = load_defaults()["garments"]
    if name not in garments:
        raise ValueError(
            f"{DEFAULTS_FILE} has no defaults for the garment '{name}'. "
            f"It has: {', '.join(garments)}."
        )
    return garments[name]
