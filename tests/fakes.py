"""Stand-ins for the tests: a drawn pair of trousers and fake detectors.

The tests need no model weights and no detection engine. A fake detector has
the same ``detect()`` method as a detection engine object and returns fixed
results shaped like its ``Detection``.
"""

from types import SimpleNamespace

import cv2
import numpy as np

FRAME_SIZE = (1400, 900)          # (height, width)

# A pair of trousers lying flat: waist at the top, two legs, a gap between them.
TROUSER_OUTLINE = np.array([
    (200, 100), (700, 100),       # waist, left to right
    (760, 1300), (520, 1300),     # right leg: outer edge down, hem
    (450, 600),                   # crotch
    (380, 1300), (140, 1300),     # left leg: hem
], dtype=np.int32)

FLY_TOP = (450, 140)
FLY_BOTTOM = (450, 560)


def trouser_frame():
    """A light image with a dark pair of trousers drawn on it, as a BGR array."""
    frame = np.full((*FRAME_SIZE, 3), 235, dtype=np.uint8)
    cv2.fillPoly(frame, [TROUSER_OUTLINE], (60, 60, 60))
    return frame


def blank_frame():
    """A plain light image with no garment on it."""
    return np.full((*FRAME_SIZE, 3), 235, dtype=np.uint8)


def detection(box=(0, 0, 10, 10), confidence=0.9, keypoints=None, mask=None):
    """One result, with the fields of the detection engine's ``Detection``."""
    return SimpleNamespace(
        box=box, confidence=confidence, class_id=0, class_name="fake",
        mask=mask, keypoints=keypoints, keypoint_confidence=None,
    )


class FakeDetector:
    """Returns the same results for every image, and remembers what it was given."""

    def __init__(self, results=None):
        self.results = results or []
        self.images = []
        self.closed = False

    def detect(self, image, conf_threshold=0.5):
        self.images.append(image)
        return self.results

    def close(self):
        self.closed = True


class FakeCrotchDetector(FakeDetector):
    """Answers with the fly top and bottom, in the pixels of the crop it is given.

    The real crotch model sees a crop hanging from the waist, not the frame.
    ``crop_origin`` is where that crop starts in the frame, so the fake can
    answer in crop pixels as the real model does.
    """

    def __init__(self, crop_origin, with_keypoints=True):
        super().__init__()
        self.crop_origin = crop_origin
        self.with_keypoints = with_keypoints

    def detect(self, image, conf_threshold=0.5):
        self.images.append(image)
        ox, oy = self.crop_origin
        top = (FLY_TOP[0] - ox, FLY_TOP[1] - oy)
        bottom = (FLY_BOTTOM[0] - ox, FLY_BOTTOM[1] - oy)
        if self.with_keypoints:
            return [detection(keypoints=np.array([top, bottom], dtype=float))]
        return [detection(box=(top[0] - 20, top[1], top[0] + 20, bottom[1]))]


def beltline_detector():
    """A fake beltline detector: a waistband strip across the top of the trousers."""
    mask = np.zeros(FRAME_SIZE, dtype=bool)
    mask[100:160, 205:695] = True
    return FakeDetector([detection(mask=mask)])
