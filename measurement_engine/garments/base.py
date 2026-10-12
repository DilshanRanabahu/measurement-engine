"""The shape every garment follows."""

import os
from abc import ABC, abstractmethod

import cv2
import numpy as np

from ..annotation import annotate
from ..defaults import garment_defaults, run_defaults
from ..logger import get_logger
from ..result import MeasurementResult
from ..tools import image_processor

logger = get_logger(__name__)


class BaseGarment(ABC):
    """Shared code for every garment class. Do not use this class directly.

    A garment class sets the class attributes below and writes
    ``_find_keypoints``. Everything else (reading the image, cutting the
    garment's outline, drawing, building the result) is done here, the same
    way for every garment.

    The models are run by the detection engine. Create its objects yourself
    and pass them in; the garment only calls ``detect()`` on them::

        from detection_engine import PoseDetection
        from measurement_engine import Trousers

        with Trousers(PoseDetection("crotch.pt")) as trousers:
            result = trousers.detect_keypoints("front.jpg", view="front")

    No default value is written in the code. The garment's pixel distances,
    outline threshold and drawing sizes come from ``defaults.json`` (see
    ``defaults.py``); the arguments below only replace the values you name.

    Attributes:
        NAME: The garment's name, as used in the ``GARMENTS`` registry and in
            ``defaults.json``.
        VIEWS: The sides of the garment it can work on, e.g. ``("front", "back")``.
        REQUIRED_DETECTORS: Names of the detectors it cannot work without.
        OPTIONAL_DETECTORS: Names of detectors it uses when they are given.

    Args:
        detectors: Name -> detection engine object (anything with a
            ``detect(image, conf_threshold)`` method).
        settings: Pixel distances to change, as a dictionary, e.g.
            ``{"hip_drop_px": 500}``. The rest keep their ``defaults.json`` value.
        annotation: Drawing values to change, as a dictionary, e.g.
            ``{"max_width": 1024}``. The rest keep their ``defaults.json`` value.
        segment_thresh: How strict the outline cut is (lower keeps more).
            ``None`` uses the ``defaults.json`` value.
        conf_threshold: Detections the model is less sure about than this
            (0.0 to 1.0) are dropped. ``None`` uses the ``defaults.json`` value.

    Raises:
        ValueError: A required detector is missing, a detector name is
            unknown, or ``settings`` or ``annotation`` has a name the garment
            does not have.
        TypeError: A detector has no ``detect()`` method.
    """

    NAME = None
    VIEWS = ()
    REQUIRED_DETECTORS = ()
    OPTIONAL_DETECTORS = ()

    def __init__(self, detectors, settings=None, annotation=None, segment_thresh=None,
                 conf_threshold=None):
        defaults = garment_defaults(self.NAME)
        run = run_defaults()

        self.detectors = self._check_detectors(detectors)
        self.settings = self._merge("setting", defaults["settings"], settings)
        self.annotation = self._merge("annotation setting", defaults["annotation"], annotation)
        self.segment_thresh = defaults["segment_thresh"] if segment_thresh is None else segment_thresh
        self.conf_threshold = run["conf_threshold"] if conf_threshold is None else conf_threshold
        self._annotated_image = run["annotated_image"]
        self._closed = False

    @classmethod
    def from_detectors(cls, detectors, **options):
        """Create the garment from a name -> detector dictionary.

        Every garment class takes its detectors as ``<name>_detector``
        arguments, so this works for all of them. ``builder.build_garment``
        uses it to build a garment from the settings file. ``options`` are
        the other arguments of the class (``settings``, ``annotation``, ...).
        """
        arguments = {f"{name}_detector": detector for name, detector in detectors.items()}
        return cls(**arguments, **options)

    def detect_keypoints(self, image_frame, annotated_image=None, view=None):
        """Find the measurement keypoints in one image of the garment.

        Args:
            image_frame: A path to an image file, or an image already loaded
                as a NumPy array in BGR colour order (as ``cv2.imread``
                returns it). The garment must lie on a plain background.
            annotated_image: Whether to also draw the measurement lines and
                codes on a copy of the image. ``None`` uses the
                ``defaults.json`` value.
            view: The side of the garment the image shows; one of ``VIEWS``.
                ``None`` uses the first one.

        Returns:
            A ``MeasurementResult``. Its ``keypoints`` is empty when no
            garment was found in the image.

        Raises:
            FileNotFoundError: ``image_frame`` is a path that does not exist.
            ValueError: The file is not a readable image, or the view is unknown.
            TypeError: ``image_frame`` is neither a path nor a loaded image.
            RuntimeError: The garment has been closed.
        """
        if self._closed:
            raise RuntimeError(
                f"This {type(self).__name__} has been closed. Create a new one to detect again."
            )
        if annotated_image is None:
            annotated_image = self._annotated_image
        view = self._check_view(view)
        frame = self._read_image(image_frame)

        mask, bbox, contour = image_processor.segmentor(
            frame, thresh=self.segment_thresh, resolution=frame.shape[:2]
        )
        if frame.ndim == 2 or frame.shape[2] == 1:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        keypoints, landmarks = {}, {}
        if not contour:
            logger.warning("No garment found in the image")
        else:
            keypoints, landmarks = self._find_keypoints(frame, mask, bbox, contour, view)

        result = MeasurementResult(
            garment=self.NAME, view=view, keypoints=keypoints, landmarks=landmarks
        )
        if annotated_image:
            result.annotated_image = annotate(frame, keypoints, self.annotation)
        return result

    @abstractmethod
    def _find_keypoints(self, frame, mask, bbox, contour, view):
        """Find the garment's keypoints. Each garment writes its own version.

        Args:
            frame: The image, as a BGR NumPy array.
            mask: The garment's outline: 255 on the outline, 0 elsewhere.
            bbox: The outline's box as ``(x, y, width, height)``.
            contour: The outline as a list holding one OpenCV contour.
            view: The side of the garment, already checked against ``VIEWS``.

        Returns:
            ``(keypoints, landmarks)``: code -> list of ``(x, y)`` points, and
            landmark name -> ``(x, y)`` point or ``None``.
        """

    def close(self):
        """Release the detectors and the memory their models hold.

        The garment cannot be used afterwards. Calling it twice is harmless.
        """
        for detector in self.detectors.values():
            if hasattr(detector, "close"):
                detector.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _attempt(self, what, function, *args, default=None):
        """Run one step; if it fails, log a warning and carry on with ``default``.

        One landmark that cannot be found must not cost the measurements that
        do not need it.
        """
        try:
            return function(*args)
        except Exception as error:
            logger.warning("%s failed: %s", what, error)
            return default

    def _check_detectors(self, detectors):
        """Check the detectors that were passed and drop the optional ones left out."""
        detectors = {name: detector for name, detector in dict(detectors or {}).items()
                     if detector is not None}
        allowed = tuple(self.REQUIRED_DETECTORS) + tuple(self.OPTIONAL_DETECTORS)

        unknown = [name for name in detectors if name not in allowed]
        if unknown:
            raise ValueError(
                f"{type(self).__name__} has no detector named {', '.join(unknown)}. "
                f"It uses: {', '.join(allowed)}."
            )
        missing = [name for name in self.REQUIRED_DETECTORS if name not in detectors]
        if missing:
            raise ValueError(f"{type(self).__name__} needs a detector for: {', '.join(missing)}.")

        for name, detector in detectors.items():
            if not callable(getattr(detector, "detect", None)):
                raise TypeError(
                    f"The '{name}' detector must be a detection engine object with a "
                    f"detect() method, not {type(detector).__name__}."
                )
        return detectors

    def _merge(self, kind, defaults, changes):
        """Return the defaults with the named values replaced by ``changes``."""
        if changes is None:
            return dict(defaults)
        if not isinstance(changes, dict):
            raise TypeError(
                f"{type(self).__name__} {kind}s must be a dictionary or None, "
                f"not {type(changes).__name__}."
            )
        unknown = [name for name in changes if name not in defaults]
        if unknown:
            raise ValueError(
                f"Unknown {type(self).__name__} {kind}: {', '.join(unknown)}. "
                f"Allowed: {', '.join(defaults)}."
            )
        return {**defaults, **changes}

    def _check_view(self, view):
        """Return the view to use, or raise if the garment does not have it."""
        if view is None:
            return self.VIEWS[0]
        view = str(view).lower()
        if view not in self.VIEWS:
            raise ValueError(
                f"{type(self).__name__} has no view '{view}'. Use one of: {', '.join(self.VIEWS)}."
            )
        return view

    def _read_image(self, image_frame):
        """Accept an image path or an image already loaded in memory."""
        if isinstance(image_frame, (str, os.PathLike)):
            path = os.fspath(image_frame)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Image file not found: {path}")
            frame = cv2.imread(path)
            if frame is None:
                raise ValueError(f"Could not read image: {path}")
            return frame

        if not isinstance(image_frame, np.ndarray):
            raise TypeError(
                f"image_frame must be a file path or a loaded image, not {type(image_frame).__name__}."
            )
        return image_frame
