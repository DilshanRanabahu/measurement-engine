"""Garment classes.

A garment class is the only place that knows one garment: which detectors it
needs, how to turn their results into keypoints, and which measurement codes
it has. Every garment follows the shape defined by ``base.BaseGarment``, which
is why the rest of the package can use any of them in the same way.

``GARMENTS`` maps the name a user gives as ``garment`` in the settings file to
the class for that garment.

Adding a new garment (for example t-shirts)
-------------------------------------------
1. Add a module to this folder, e.g. ``tshirts.py``, with a class that extends
   ``BaseGarment``: set ``NAME``, ``VIEWS`` and ``REQUIRED_DETECTORS``, take
   the detectors as ``<name>_detector`` arguments, and write
   ``_find_keypoints``.
2. Import the class below and add one line to ``GARMENTS``.
3. Add the garment's default values to ``defaults.json`` under ``garments``.

Nothing else in the package needs to change.
"""

from .base import BaseGarment
from .trousers import Trousers

# The name the user gives as `garment` -> the class for that garment.
GARMENTS = {
    "trousers": Trousers,
}

__all__ = ["BaseGarment", "GARMENTS", "Trousers"]
