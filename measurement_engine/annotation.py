"""Drawing keypoints on the image.

``annotate()`` turns the keypoints a garment found into the annotated image.
It only draws: it does not know how the points were found or which garment
they belong to. The drawing itself is done by the toolkit in ``tools/``.

How it draws (image width, line and text sizes, the watermark) is not decided
here. The values come in as ``options``, which a garment reads from
``defaults.json`` and a settings file can change.
"""

import cv2

from .tools import Annotation, downscale_for_annotation, normalize_annotation_style, scale_point
from .tools.watermark import add_watermark

# The drawing values annotate() needs; all of them must be in `options`.
OPTION_NAMES = ("max_width", "watermark", "label_text_size", "fixed_tip_size", "arrow_thickness")


def annotate(frame, keypoints, options, labels=None, style=None):
    """Return a copy of the image with every measurement drawn on it.

    Each measurement is drawn as one line through its points (a straight line
    for two points, a V for three) with arrow heads at its two ends and one
    label. The image is made smaller first, so the result is a preview and
    not a full-size copy; the input image is never changed.

    Args:
        frame: The image, as a BGR (or grey) NumPy array.
        keypoints: Code -> list of ``(x, y)`` points in ``frame`` pixels, as
            in ``MeasurementResult.keypoints``.
        options: The drawing values, as a dictionary with every name in
            ``OPTION_NAMES``:

            * ``max_width``: the widest the annotated image may be, in
              pixels. A narrower image is not enlarged.
            * ``watermark``: whether to add the logo in the bottom-right corner.
            * ``label_text_size``: font size of the labels.
            * ``fixed_tip_size``: size of the arrow heads.
            * ``arrow_thickness``: thickness of the lines.
        labels: Code -> text to draw for it. A code that is not listed is
            labelled with the code itself.
        style: Optional size multipliers and colours for the drawing; see
            ``tools.annotate.normalize_annotation_style``.

    Returns:
        The annotated image, as a BGR NumPy array.

    Raises:
        ValueError: ``options`` lacks one of the drawing values.
    """
    missing = [name for name in OPTION_NAMES if name not in options]
    if missing:
        raise ValueError(f"Missing annotation setting: {', '.join(missing)}.")

    if frame.ndim == 2 or frame.shape[2] == 1:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    canvas, scale = downscale_for_annotation(frame, max_width=options["max_width"])
    drawer = Annotation(
        label_text_size=options["label_text_size"],
        fixed_tip_size=options["fixed_tip_size"],
        arrow_thickness=options["arrow_thickness"],
        style=normalize_annotation_style(style),
    )
    drawer.clear_labels()

    labels = labels or {}
    paths = []
    for code, points in keypoints.items():
        if not points or len(points) < 2 or any(point is None for point in points):
            continue
        scaled = [scale_point(point, scale) for point in points]
        paths.append((scaled, str(labels.get(code, code))))
    drawer.draw_measurement_paths(canvas, paths)

    if options["watermark"]:
        canvas = add_watermark(canvas)
    return canvas
