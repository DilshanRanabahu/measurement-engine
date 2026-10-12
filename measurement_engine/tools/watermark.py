import os

import cv2
import numpy as np

from ..logger import get_logger

logger = get_logger(__name__)

_watermark_cache = {}

# The logo ships inside the package, so the watermark works from any folder.
DEFAULT_LOGO_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "tx_logo.jpg")

def add_watermark(image, logo_path=DEFAULT_LOGO_PATH, margin=10, opacity=0.4):
    """Overlay watermark logo at bottom right corner of the image with adjustable transparency (opacity: 0.0-1.0)."""
    try:
        if logo_path not in _watermark_cache:
            logo = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
            if logo is None:
                logger.warning(f"Watermark logo not found: {logo_path}")
                return image
            _watermark_cache[logo_path] = logo
        logo = _watermark_cache[logo_path].copy()
        # Resize logo if too large
        scale = min(image.shape[1] / 6 / logo.shape[1], image.shape[0] / 6 / logo.shape[0], 1.0)
        logo = cv2.resize(logo, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h_logo, w_logo = logo.shape[:2]
        # If logo has alpha channel, use it for blending
        if logo.shape[2] == 4:
            alpha_logo = logo[:, :, 3] / 255.0
            logo_rgb = logo[:, :, :3]
        else:
            alpha_logo = np.ones((h_logo, w_logo))
            logo_rgb = logo
        # Apply global opacity to the logo alpha
        alpha_logo = alpha_logo * opacity
        # Position: bottom right
        y1 = image.shape[0] - h_logo - margin
        y2 = y1 + h_logo
        x1 = image.shape[1] - w_logo - margin
        x2 = x1 + w_logo
        # Blend logo onto image
        roi = image[y1:y2, x1:x2]
        for c in range(3):
            roi[:, :, c] = (alpha_logo * logo_rgb[:, :, c] + (1 - alpha_logo) * roi[:, :, c]).astype(np.uint8)
        image[y1:y2, x1:x2] = roi
    except Exception as e:
        logger.warning(f"Watermarking failed: {e}")
    return image
