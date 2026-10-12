"""Pixel-space geometry helpers shared by every garment.

A garment mask here is the one ``tools.image_processor.segmentor`` returns: a
``uint8`` image that is 255 on the garment's outline and 0 elsewhere. Points
are ``(x, y)`` tuples in image pixels, and distances are in pixels.

These helpers know nothing about any one garment. They build on the toolkit
in ``tools/``.
"""

import cv2
import numpy as np

from .logger import get_logger
from .tools import mask_analyzer

logger = get_logger(__name__)


def to_point(point):
    """Return a point as a plain ``(int, int)`` tuple, or ``None``."""
    if point is None:
        return None
    return (int(round(float(point[0]))), int(round(float(point[1]))))


def midpoint(point1, point2):
    """Return the point halfway between two points, or ``None`` if one is missing."""
    if point1 is None or point2 is None:
        return None
    return ((point1[0] + point2[0]) // 2, (point1[1] + point2[1]) // 2)


def unit_direction(start, end):
    """Return the direction from ``start`` to ``end`` as a length-1 vector.

    Returns ``None`` when a point is missing or the two points are the same.
    """
    if start is None or end is None:
        return None
    direction = np.array(end, dtype=np.float64) - np.array(start, dtype=np.float64)
    length = float(np.linalg.norm(direction))
    if length < 1e-6:
        return None
    return direction / length


def move_point(point, direction, distance):
    """Return ``point`` moved ``distance`` pixels along ``direction``."""
    return (point[0] + distance * direction[0], point[1] + distance * direction[1])


def clamp_point(point, mask):
    """Return the point moved inside the image, as ints, or ``None``."""
    if point is None or mask is None:
        return None
    height, width = mask.shape[:2]
    x, y = to_point(point)
    return (max(0, min(x, width - 1)), max(0, min(y, height - 1)))


def nearest_edge_point(mask, point):
    """Return the garment outline point closest to ``point``, or ``None``."""
    safe_point = clamp_point(point, mask)
    if safe_point is None:
        return None
    try:
        return to_point(mask_analyzer.find_closest_boundary_point(mask, safe_point))
    except Exception as error:
        logger.warning("Nearest edge point not found for %s: %s", point, error)
        return None


def outline_points(mask):
    """Return every point of the garment's outer outline, in order, as an (N, 2) array."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.int32)
    return np.vstack(contours).reshape(-1, 2)


def closest_outline_point(mask, point):
    """Return the point of the outer outline closest to ``point``, or ``None``."""
    if point is None or mask is None:
        return None
    points = outline_points(mask)
    if len(points) == 0:
        return None
    distances = np.sum((points - np.array(point)) ** 2, axis=1)
    return to_point(points[np.argmin(distances)])


def filled_silhouette(mask):
    """Return the garment as a filled shape (255 inside the outer outline).

    A light pocket or label leaves a hole in a mask. Walking across the
    filled shape cannot stop at such a hole.
    """
    silhouette = np.zeros_like(mask, dtype=np.uint8)
    outer, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(silhouette, outer, -1, 255, thickness=cv2.FILLED)
    return silhouette


def edge_point_at_level(mask, point, down, away_from, max_steps=1500):
    """Return the garment edge point level with ``point``.

    Walks square to the ``down`` direction, on the side facing away from
    ``away_from``: outward to the last garment pixel when the point is on the
    garment, inward to the first one when it is off it. Unlike the nearest
    edge point, this cannot slide up or down a sloping edge, so the result
    stays at the same level as ``point``.

    Args:
        mask: The garment mask.
        point: The point whose level is wanted.
        down: Length-1 direction that counts as "down" the garment.
        away_from: A point in the middle of the garment; the walk goes to the
            side of ``point`` that faces away from it.
        max_steps: The longest walk, in pixels.

    Returns:
        The edge point, or ``None`` when an input is missing.
    """
    if point is None or down is None or away_from is None:
        return None

    outward = np.array([-down[1], down[0]], dtype=np.float64)
    to_side = np.array(point, dtype=np.float64) - np.array(away_from, dtype=np.float64)
    if np.dot(outward, to_side) < 0:
        outward = -outward

    silhouette = filled_silhouette(mask)
    height, width = silhouette.shape[:2]
    start = clamp_point(point, silhouette)
    on_garment = silhouette[start[1], start[0]] == 255
    step = outward if on_garment else -outward

    last_on = start if on_garment else None
    x, y = float(start[0]), float(start[1])
    for _ in range(max_steps):
        x += step[0]
        y += step[1]
        xi, yi = int(round(x)), int(round(y))
        if xi < 0 or xi >= width or yi < 0 or yi >= height:
            break
        if on_garment:
            if silhouette[yi, xi] != 255:
                return last_on
            last_on = (xi, yi)
        elif silhouette[yi, xi] == 255:
            return (xi, yi)

    return nearest_edge_point(mask, start)


def far_edge_along_angle(mask, start, angle_deg, max_steps=2000):
    """Return the last outline pixel met when walking from ``start`` at an angle.

    ``tools.mask_analyzer.find_point_at_angle`` returns the nearest outline
    pixel, which is the start itself when the start is on the outline. This
    walks the whole ray and returns the far side, for example the outer edge
    of a trouser leg from a point on its inner edge.

    Args:
        mask: The garment mask.
        start: The point to walk from.
        angle_deg: The direction in degrees (0 is right, 90 is down).
        max_steps: The longest walk, in pixels.
    """
    if start is None or mask is None:
        return None
    height, width = mask.shape[:2]
    dx = float(np.cos(np.radians(angle_deg)))
    dy = float(np.sin(np.radians(angle_deg)))
    x, y = float(start[0]), float(start[1])
    last_white = None
    for _ in range(max_steps):
        xi, yi = int(round(x)), int(round(y))
        if xi < 0 or xi >= width or yi < 0 or yi >= height:
            break
        if mask[yi, xi] == 255:
            last_white = (xi, yi)
        x += dx
        y += dy
    return last_white


def walk_outline(mask, start, distance_px, toward=None):
    """Walk along the garment outline from ``start`` and return the point reached.

    Args:
        mask: The garment mask.
        start: Where to start; the closest outline point is used.
        distance_px: How far to walk along the outline, in pixels.
        toward: A point that tells which way round to walk: the shorter way to
            it. Without it the walk goes the way that leads down the image.

    Returns:
        The outline point at that distance, or ``None`` when the outline is
        too short or an input is missing.
    """
    if start is None or mask is None:
        return None
    points = outline_points(mask)
    count = len(points)
    if count < 2:
        return None

    start_index = int(np.argmin(np.sum((points - np.array(start)) ** 2, axis=1)))
    forward = [(start_index + i) % count for i in range(count)]
    backward = [(start_index - i) % count for i in range(count)]

    if toward is not None:
        toward_index = int(np.argmin(np.sum((points - np.array(toward)) ** 2, axis=1)))
        steps_forward = (toward_index - start_index) % count
        steps_backward = (start_index - toward_index) % count
        chosen = forward if steps_forward < steps_backward else backward
    else:
        lookahead = min(50, count - 1)
        goes_down = points[forward[lookahead]][1] > points[backward[lookahead]][1]
        chosen = forward if goes_down else backward

    path = points[chosen[:count // 2]].astype(np.float64)
    if len(path) < 2:
        return None
    steps = np.sqrt((np.diff(path, axis=0) ** 2).sum(axis=1))
    walked = np.cumsum(steps)

    index = int(np.searchsorted(walked, distance_px))
    if index >= len(walked):
        return None
    return to_point(path[index + 1])
