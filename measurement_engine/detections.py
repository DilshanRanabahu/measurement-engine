"""Reading detection engine results.

The detection engine returns a list of ``Detection`` for every image. These
helpers pick out the part a garment needs (the best result, its mask) and
prepare an image before it is given to a detector. They know nothing about
any one garment.
"""

import cv2
import numpy as np


def best_detection(detections):
    """Return the detection the model is most sure about, or ``None``.

    Args:
        detections: The list returned by a detection engine ``detect()`` call.
    """
    if not detections:
        return None
    return max(detections, key=lambda detection: detection.confidence)


def best_mask(detections, image_shape):
    """Return the most confident segmentation mask as a 0/255 image, or ``None``.

    Args:
        detections: The list returned by an ``ObjectSegmentation.detect()`` call.
        image_shape: The shape of the image the mask belongs to. A mask of
            another size is resized to it.

    Returns:
        A ``uint8`` array the size of the image, 255 where the object is, or
        ``None`` when nothing with a usable mask was found.
    """
    with_masks = [d for d in (detections or []) if d.mask is not None and np.any(d.mask)]
    best = best_detection(with_masks)
    if best is None:
        return None

    mask = np.asarray(best.mask).astype(np.uint8) * 255
    height, width = image_shape[:2]
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return mask


def enhance_contrast(image):
    """Return a grey, contrast-enhanced (CLAHE) copy of an image, in BGR layout.

    The keypoint models were trained on images prepared this way, so a crop is
    passed through here before it is given to them.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
