"""Measurement Engine: garment measurement keypoints and an annotated image.

The engine takes an image of a garment lying flat, asks the detection engine
for the model results it needs (keypoints, masks), works out where each
measurement line goes, and draws those lines on the image.

What it does
------------
* ``Trousers``  finds the trouser measurement keypoints (front and back).

Each garment has one method, ``detect_keypoints()``, which returns a
``MeasurementResult``: the keypoints for every measurement code, and the
annotated image.

Configuration
-------------
All configuration lives in JSON, none in the code. Your settings file says
which garment, view, images and models to use. Every default value is in
``defaults.json`` inside the package; your file can change any of them.
``config.py`` documents the settings.

Run it as a program
-------------------
Once the package is installed (``pip install .`` in the project folder)::

    measurement-engine my_config.json
    python -m measurement_engine my_config.json   # the same thing

It prints a table per image and, when ``save_results`` is on, writes an
annotated image and a JSON file per image into ``output_dir``.

Use it from code
----------------
The same settings file drives it from your own code::

    from measurement_engine import build_garment, load_config

    config = load_config("my_config.json")
    with build_garment(config) as trousers:
        result = trousers.detect_keypoints("front.jpg", view=config["view"])

    print(result.keypoints["D120"])

Package layout
--------------
==============  ==========================================================
result.py       ``MeasurementResult``, the result format
garments/       one module per garment, and the ``GARMENTS`` registry
detections.py   reading detection engine results
geometry.py     pixel-space helpers shared by every garment
annotation.py   drawing the keypoints on the image
output.py       printing and saving results
config.py       loads and checks the settings file
defaults.json   every default value
defaults.py     reads ``defaults.json``
builder.py      builds the detectors and the garment from the settings
__main__.py     the program entry point
tools/          the toolkit: outline, corners, cropping, drawing
==============  ==========================================================

To add a new garment, see ``garments/__init__.py``.
"""

from .builder import build_garment
from .config import load_config
from .garments import GARMENTS, BaseGarment, Trousers
from .result import MeasurementResult

__all__ = [
    "BaseGarment",
    "GARMENTS",
    "MeasurementResult",
    "Trousers",
    "build_garment",
    "load_config",
]
