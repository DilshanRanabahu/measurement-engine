"""The result format shared by every garment."""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class MeasurementResult:
    """What the engine found in one image of one garment view.

    All coordinates are in pixels of the image that was passed to
    ``detect_keypoints()``.

    Attributes:
        garment: The garment name, e.g. ``"trousers"``.
        view: The side of the garment the image shows, e.g. ``"front"``.
        keypoints: One entry per measurement code that was found. The key is
            the code (``"D120"``) and the value is the list of ``(x, y)``
            points the measurement line runs through: two points for a
            straight line, three for a V shape. A code that could not be
            found is left out.
        landmarks: The named helper points the keypoints were built from
            (``"t1"``, ``"c4"``, ...), for checking the result by eye. A
            landmark that was not found is ``None``.
        annotated_image: The image with the measurement lines and codes drawn
            on it, as a BGR array. ``None`` when it was not asked for.
    """

    garment: str
    view: str
    keypoints: dict = field(default_factory=dict)
    landmarks: dict = field(default_factory=dict)
    annotated_image: Optional[np.ndarray] = None
