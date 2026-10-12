"""
Common Annotation Module for Garment Measurements

This module provides a unified annotation system for drawing measurement visualizations
across different garment types (jackets, t-shirts, trousers, panties, etc.).

It includes general-purpose methods for:
- Linear measurements (straight lines between two points)
- Bidirectional arrows for measurements
- Curved measurements along contours
- Contour-based measurements with pathfinding
- Labels and text annotations
- Keypoint visualization
"""

import math

import cv2
import numpy as np
from .coordinate_analysis import CoordinateAnalyzer
from scipy.spatial import distance

from ..logger import get_logger

logger = get_logger(__name__)


# ============================================================================
# OPERATOR ANNOTATION STYLE
# ============================================================================
# Each garment tunes its own base sizes (a full-resolution jacket frame needs
# far heavier lines than a 768px preview), so the operator's choice is stored
# as multipliers on those bases rather than absolute sizes: 1.0 draws exactly
# what the garment always drew. Set from the scan page's settings popup and
# kept per operator in their settings file under `annotation_style`.

ANNOTATION_STYLE_KEYS = ('line_scale', 'text_scale', 'label_box_scale', 'arrow_head_scale')
ANNOTATION_STYLE_MIN = 0.5
ANNOTATION_STYLE_MAX = 2.0
ANNOTATION_STYLE_DEFAULT = 1.0

# Colours are chosen outright rather than scaled, and kept as "#rrggbb" so the
# settings file and the picker's hex box read the same. The defaults are the
# dimension style's amber (BGR 54,183,228) and red dot, so an operator who never
# opens the picker sees exactly what every scan drew before the setting existed.
ANNOTATION_COLOR_KEYS = ('arrow_color', 'point_color')
ANNOTATION_COLOR_DEFAULTS = {'arrow_color': '#e4b736', 'point_color': '#ff0000'}
ANNOTATION_RECENT_COLORS_MAX = 10


def normalize_annotation_color(value, default):
    """`value` as lowercase "#rrggbb", or `default` when it is not a 6-digit hex colour.

    The leading '#' is optional, since a hand-edited file may leave it off.
    Named colours and 3-digit shorthand fall back rather than guess.
    """
    if isinstance(value, str):
        text = value.strip().lstrip('#')
        if len(text) == 6 and all(c in '0123456789abcdefABCDEF' for c in text):
            return '#' + text.lower()
    return default


def hex_to_bgr(value):
    """"#rrggbb" -> an OpenCV (b, g, r) tuple."""
    text = value.lstrip('#')
    r, g, b = (int(text[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def normalize_recent_colors(raw):
    """The operator's recent picker colours: valid hex only, no repeats, newest first, capped."""
    recent = []
    for value in raw if isinstance(raw, list) else []:
        color = normalize_annotation_color(value, None)
        if color and color not in recent:
            recent.append(color)
    return recent[:ANNOTATION_RECENT_COLORS_MAX]


def normalize_annotation_style(raw):
    """Every scale key as a float clamped to [MIN, MAX], every colour key as "#rrggbb".

    Settings files are hand-edited and the popup posts client input, so
    anything missing or unusable falls back to 1.0 (the garment's own size)
    or the default colour instead of failing the annotation. Unknown keys
    are dropped.
    """
    raw = raw if isinstance(raw, dict) else {}
    style = {}
    for key in ANNOTATION_STYLE_KEYS:
        value = raw.get(key, ANNOTATION_STYLE_DEFAULT)
        try:
            # bool is an int subclass; True would silently read as 100%.
            value = ANNOTATION_STYLE_DEFAULT if isinstance(value, bool) else float(value)
        except (TypeError, ValueError):
            value = ANNOTATION_STYLE_DEFAULT
        if not math.isfinite(value):
            value = ANNOTATION_STYLE_DEFAULT
        style[key] = min(ANNOTATION_STYLE_MAX, max(ANNOTATION_STYLE_MIN, value))
    for key in ANNOTATION_COLOR_KEYS:
        style[key] = normalize_annotation_color(raw.get(key), ANNOTATION_COLOR_DEFAULTS[key])
    return style


def _segment_poly(p, q, half_width, trim=0.0):
    """Line p->q as a convex quad `half_width` either side, with `trim` px cut off each end."""
    length = math.dist(p, q)
    if length <= 2 * trim:
        return np.zeros((0, 2), np.float32)
    ux, uy = (q[0] - p[0]) / length, (q[1] - p[1]) / length
    a = (p[0] + ux * trim, p[1] + uy * trim)
    b = (q[0] - ux * trim, q[1] - uy * trim)
    nx, ny = -uy * half_width, ux * half_width
    return np.array([[a[0] + nx, a[1] + ny], [b[0] + nx, b[1] + ny],
                     [b[0] - nx, b[1] - ny], [a[0] - nx, a[1] - ny]], np.float32)


def _grow_triangle(tri, margin):
    """`tri` scaled about its incentre so every edge moves out by `margin` px."""
    a, b, c = tri
    la, lb, lc = np.linalg.norm(b - c), np.linalg.norm(c - a), np.linalg.norm(a - b)
    perimeter = la + lb + lc
    ab, ac = b - a, c - a
    area = abs(float(ab[0] * ac[1] - ab[1] * ac[0])) / 2
    if perimeter <= 0 or area <= 0:
        return tri
    centre = (la * a + lb * b + lc * c) / perimeter
    inradius = 2 * area / perimeter
    return (centre + (tri - centre) * ((inradius + margin) / inradius)).astype(np.float32)


def _poly_overlap(a, b):
    """Area shared by two convex polygons (float32 Nx2); 0 when either is empty."""
    if len(a) < 3 or len(b) < 3:
        return 0.0
    area, _ = cv2.intersectConvexConvex(a, b)
    return max(0.0, float(area))


def _poly_near(poly, point, radius):
    """True when `poly`'s bounding box comes within `radius` px of `point`."""
    x0, y0 = poly.min(axis=0)
    x1, y1 = poly.max(axis=0)
    dx = max(x0 - point[0], 0.0, point[0] - x1)
    dy = max(y0 - point[1], 0.0, point[1] - y1)
    return math.hypot(dx, dy) < radius


def _parallel_clash(p, q, r, s, max_sin, gap):
    """How segment r->s lies along p->q, when the two would draw on top of each other.

    Returns r->s's signed distances from the line p->q (positive on the side
    of its normal (-uy, ux)) at the two ends of the stretch they share, or
    None when they are clear: not near-parallel (|sin| of the angle above
    `max_sin`), sharing less than a third of the shorter one's length, or at
    least `gap` px apart on one side all along it.
    """
    length, other = math.dist(p, q), math.dist(r, s)
    if length < 1 or other < 1:
        return None
    ux, uy = (q[0] - p[0]) / length, (q[1] - p[1]) / length
    vx, vy = (s[0] - r[0]) / other, (s[1] - r[1]) / other
    if abs(ux * vy - uy * vx) > max_sin:
        return None
    tr = (r[0] - p[0]) * ux + (r[1] - p[1]) * uy
    ts = (s[0] - p[0]) * ux + (s[1] - p[1]) * uy
    lo, hi = max(0.0, min(tr, ts)), min(length, max(tr, ts))
    if hi - lo < min(length, other) / 3:
        return None

    def offset_at(t):
        # The point of r->s over position t along p->q, as a distance off p->q.
        w = (t - tr) / (ts - tr)
        x, y = r[0] + (s[0] - r[0]) * w, r[1] + (s[1] - r[1]) * w
        return -uy * (x - p[0]) + ux * (y - p[1])

    d_lo, d_hi = offset_at(lo), offset_at(hi)
    if d_lo * d_hi > 0 and min(abs(d_lo), abs(d_hi)) >= gap:
        return None
    return d_lo, d_hi


def _simplify_keeping_ends(pts, epsilon):
    """approxPolyDP an open curve without moving its two ends.

    The curve is split at its farthest point from the start and each half is
    simplified on its own. A curve that ends where it starts (the panty
    leghole loop) gave approxPolyDP identical ends, and it then began the
    result at another point: the left leghole's end moved 15 px off D58's end
    and drew as a second dot beside it.
    """
    far = max(range(len(pts)), key=lambda n: math.dist(pts[0], pts[n]))
    if far == 0:
        return pts

    def simplify(part):
        if len(part) <= 2:
            return list(part)
        approx = cv2.approxPolyDP(np.array(part, np.int32).reshape(-1, 1, 2), epsilon, False)
        out = [tuple(int(v) for v in p[0]) for p in approx]
        return out if out and out[0] == part[0] and out[-1] == part[-1] else list(part)

    return simplify(pts[:far + 1])[:-1] + simplify(pts[far:])


def _point_along(pts, distance):
    """The point `distance` px along the polyline `pts` from its start (its end if shorter)."""
    for p, q in zip(pts, pts[1:]):
        seg = math.dist(p, q)
        if seg > 0 and distance <= seg:
            t = distance / seg
            return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
        distance -= seg
    return pts[-1]


def _dash_segments(p, q, dash, gap, skip=0.0):
    """Line p->q as dashes, laid from q back towards p and stopping `skip` px short of p.

    Laid from q so a whole dash always touches q (the moved line or the arrow
    tip an extension joins); any partial dash lands at p's end, where the dot
    covers it. `skip` keeps dashes out from under that dot.
    """
    length = math.dist(p, q)
    if length <= skip:
        return []
    ux, uy = (p[0] - q[0]) / length, (p[1] - q[1]) / length
    segments = []
    t = 0.0
    while t < length - skip:
        t_end = min(t + dash, length - skip)
        segments.append(((int(round(q[0] + ux * t)), int(round(q[1] + uy * t))),
                         (int(round(q[0] + ux * t_end)), int(round(q[1] + uy * t_end)))))
        t = t_end + gap
    return segments


class Annotation:
    """-purpose annotation class for drawing measurements on garment images.
    Provides flexible drawing methods that can be used across all garment type
    Supports various annotation styles used across jacket, trouser, t-shirt, and panty measurements.
    """
    
    def __init__(self, label_text_size=1.2, fixed_tip_size=20, arrow_thickness=5, style=None):
        """
        Initialize the Annotation class with configurable parameters.

        Args:
            label_text_size (float): Font size for measurement labels
            fixed_tip_size (int): Size of arrow tips
            arrow_thickness (int): Thickness of arrow lines
            style (dict): Operator multipliers from normalize_annotation_style(),
                applied on top of the sizes above. None draws them unchanged.
        """
        self.style = normalize_annotation_style(style)
        self.label_text_size = label_text_size * self.style['text_scale']
        self.fixed_tip_size = max(2, int(round(fixed_tip_size * self.style['arrow_head_scale'])))
        self.arrow_thickness = max(1, int(round(arrow_thickness * self.style['line_scale'])))
        self.arrow_outline_thickness = self.arrow_thickness + max(4, int(self.arrow_thickness * 0.7))  # Proportional outline
        # Text weight follows the garment's base line size and the text scale,
        # not the scaled line: a thicker line should not bold the labels.
        self.font_weight = max(1, int(round((int(arrow_thickness / 4) + 1) * self.style['text_scale'])))
        self.label_padding = max(2, int(round(8 * self.style['label_box_scale'])))
        # The operator's colours for the dimension style (draw_measurement_paths).
        self.arrow_color_bgr = hex_to_bgr(self.style['arrow_color'])
        self.point_color_bgr = hex_to_bgr(self.style['point_color'])
        self.coordinate_analyzer = CoordinateAnalyzer()
        self._placed_labels = []  # Track placed label rects for collision avoidance
        self._placed_dots = []    # Dimension-style dot centres, for merging near-duplicates
        self._placed_heads = []   # Dimension-style head triangles, kept clear of each other

        # Color palette for different measurements
        self.colors = {
            'red': (0, 0, 255),
            'green': (0, 255, 0),
            'blue': (255, 0, 0),
            'yellow': (0, 255, 255),
            'cyan': (255, 255, 0),
            'magenta': (255, 0, 255),
            'white': (255, 255, 255),
            'black': (0, 0, 0),
            'orange': (0, 165, 255),
            'purple': (255, 0, 128),
            'amber': (54, 183, 228),
        }

    def draw_linear_measurement(self, image, point1, point2, label, color='green', 
                                text_color='white', show_points=True):
        """
        Draw a linear measurement between two points with a label.
        
        Args:
            image (np.ndarray): Image to draw on
            point1 (tuple): First point (x, y)
            point2 (tuple): Second point (x, y)
            label (str): Measurement label text
            color (str): Color name for the line
            text_color (str): Color name for the text
            show_points (bool): Whether to draw circles at endpoints
            
        Returns:
            np.ndarray: Annotated image
        """
        if point1 is None or point2 is None:
            return image
            
        # Convert points to integers
        p1 = (int(point1[0]), int(point1[1]))
        p2 = (int(point2[0]), int(point2[1]))
        
        # Get colors
        line_color = self.colors.get(color, self.colors['green'])
        txt_color = self.colors.get(text_color, self.colors['white'])
        outline_color = self.colors['black']
        
        # Draw outline line first (thicker, black)
        cv2.line(image, p1, p2, outline_color, self.arrow_outline_thickness if hasattr(self, 'arrow_outline_thickness') else self.arrow_thickness + 6, lineType=cv2.LINE_AA)
        # Draw main line (thinner, colored)
        cv2.line(image, p1, p2, line_color, self.arrow_thickness, lineType=cv2.LINE_AA)
        
        # Draw endpoint circles if requested
        if show_points:
            cv2.circle(image, p1, self.fixed_tip_size, line_color, -1)
            cv2.circle(image, p2, self.fixed_tip_size, line_color, -1)
        
        # Anchor the label at the line midpoint; the text helper offsets the box
        # perpendicular to the line (scaled to the box size) so it never overlaps.
        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = np.sqrt(dx*dx + dy*dy)
        perp_dir = (-dy / length, dx / length) if length > 0 else None

        # Draw label with background, offset clear of the line
        self._draw_text_with_background(image, label, (mid_x, mid_y), txt_color,
                                        perp_dir=perp_dir)
        
        return image

    def draw_bidirectional_arrow(self, image, point1, point2, label, color='blue',
                                 text_color='white', arrow_style='double'):
        """
        Draw a bidirectional arrow between two points.
        
        Args:
            image (np.ndarray): Image to draw on
            point1 (tuple): First point (x, y)
            point2 (tuple): Second point (x, y)
            label (str): Measurement label text
            color (str): Color name for the arrow
            text_color (str): Color name for the text
            arrow_style (str): 'double' caps both ends, 'single' caps point2 only,
                'none' caps neither. The latter two exist for the legs of a
                multi-point measurement: only the two ends of the whole path are
                real ends, and capping every leg plants arrow heads at the joints.
            
        Returns:
            np.ndarray: Annotated image
        """
        if point1 is None or point2 is None:
            return image
            
        p1 = (int(point1[0]), int(point1[1]))
        p2 = (int(point2[0]), int(point2[1]))
        
        arrow_color = self.colors.get(color, self.colors['blue'])
        txt_color = self.colors.get(text_color, self.colors['white'])
        outline_color = self.colors['black']
        
        # Draw outline line first (thicker, black)
        cv2.line(image, p1, p2, outline_color, self.arrow_outline_thickness, lineType=cv2.LINE_AA)
        # Draw main line (thinner, colored)
        cv2.line(image, p1, p2, arrow_color, self.arrow_thickness, lineType=cv2.LINE_AA)
        
        # Calculate angles for arrow heads
        angle_p1_to_p2 = np.arctan2(p2[1] - p1[1], p2[0] - p1[0])
        angle_p2_to_p1 = np.arctan2(p1[1] - p2[1], p1[0] - p2[0])
        
        # Draw custom arrow heads, per arrow_style (default caps both ends).
        if arrow_style == 'double':
            self._draw_arrow_head(image, p1, angle_p2_to_p1, self.fixed_tip_size, arrow_color, outline_color)
        if arrow_style in ('double', 'single'):
            self._draw_arrow_head(image, p2, angle_p1_to_p2, self.fixed_tip_size, arrow_color, outline_color)
        
        # Anchor the label at the line midpoint; the text helper offsets the box
        # perpendicular to the line so it never overlaps the arrow.
        if label:
            mid_x = (p1[0] + p2[0]) // 2
            mid_y = (p1[1] + p2[1]) // 2
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            length = np.sqrt(dx*dx + dy*dy)
            perp_dir = (-dy / length, dx / length) if length > 0 else None
            self._draw_text_with_background(image, label, (mid_x, mid_y), txt_color,
                                            perp_dir=perp_dir)

        return image

    # ------------------------------------------------------------------------
    # Dimension style: thin amber paths, a dot on every point, one small label
    # ------------------------------------------------------------------------

    def draw_measurement_paths(self, image, paths, color=None,
                               ring_color=(35, 35, 35), label_bg=(20, 20, 20),
                               dot_color=None, outline_color=(20, 20, 20)):
        """Draw whole measurements in the dimension style.

        `paths` is a list of (points, label) or (points, label, kind), in canvas
        coordinates, one entry per measurement:
          'line'   (default) a straight pair or a V such as trouser D140; a dot
                   on every point.
          'curve'  a traced contour (panty gusset seam, waistband); dots and
                   heads at its two ends only, label at half its length.
          'closed' a loop (panty leghole); no heads or dots, since a loop has
                   no ends.
          'dots'   points only, no line or label.
        A path is drawn as one polyline with arrow heads at its two outer ends
        only and a single label; drawing a V as two arrows put a label on each
        leg and stacked two arrow heads at the tip.

        Everything is drawn in layers across all paths (lines, then heads, then
        dots, then labels), so a later line never cuts through an earlier dot or
        label. Points closer than a dot's width are merged into one dot: the
        D150 end and the lifted D100 end sit ~5 px apart at preview width and
        read as a smudge when both are drawn.

        Several measurements often end on one point (trouser D110, D090 and
        D150 all start at the crotch, with the D140 V tip beside it). A head
        that would overlap another head, another measurement's line or a
        neighbouring dot slides back along its own line until it is clear, so
        it still points at its own point (see _place_head).

        Lines and heads carry a 1 px dark outline (`outline_color`): amber on
        light fabric (a pale grey trouser, a white brief) washed out. Every
        outline is drawn before any amber, so where two lines cross the
        outline of the later one never cuts across the earlier one.

        A straight pair lying along another measurement's line is drawn beside
        it instead, joined to its own points by extension lines, as on an
        engineering drawing (see _offset_parallel_pairs). Trouser D090 lies
        along the right leg of D140 whenever the D140 drop lands at the crotch,
        and panty D53 along D61; each pair drew as one line with its two labels
        stacked, and the shorter one's label read as belonging to the longer.

        `color` (lines, heads, label text) and `dot_color` default to the
        operator's `arrow_color` / `point_color` from the style; a palette name
        or BGR tuple passed in overrides them.
        """
        line_color = self._resolve_color(color, self.arrow_color_bgr)
        thick = self.arrow_thickness
        dot_r = max(3, thick + 2)
        # The head's tip stops a clear gap short of the dot's edge, and the line
        # stops inside the head, so nothing but the dot marks the point itself.
        # A head touching its dot read as one blob and hid where the point was.
        head_inset = dot_r + max(3, thick + 1)
        head_size = self.fixed_tip_size * 1.25
        reach = head_inset + 3 * head_size + dot_r

        clean = []
        for entry in paths:
            points, label = entry[0], entry[1]
            kind = entry[2] if len(entry) > 2 else 'line'
            pts = [(int(round(p[0])), int(round(p[1]))) for p in (points or []) if p is not None]
            if kind == 'closed' and len(pts) > 20:
                # Mask contours step pixel by pixel; the jitter reads as a fuzzy line.
                approx = cv2.approxPolyDP(np.array(pts, np.int32).reshape(-1, 1, 2), 1.5, True)
                if approx is not None and len(approx) >= 2:
                    pts = [tuple(int(v) for v in p[0]) for p in approx]
            elif kind == 'curve' and len(pts) > 20:
                pts = _simplify_keeping_ends(pts, 1.5)
            if len(pts) >= (1 if kind == 'dots' else 2):
                clean.append((pts, label, kind))

        self._placed_dots = []
        for pts, _, kind in clean:
            if kind == 'closed':
                continue
            for p in (pts if kind in ('line', 'dots') else (pts[0], pts[-1])):
                if not any(math.dist(p, q) < dot_r * 2 for q in self._placed_dots):
                    self._placed_dots.append(p)

        # After the dots, so a moved pair keeps its dots on the points it
        # measured. Two heads side by side need their two half-widths and a
        # line's width of clear space between them.
        gap = 2 * head_size * 0.45 + thick + 2
        # Nearly as heavy as the lines: a 1 px extension line vanished on dark
        # denim and left the moved line looking detached from its points.
        ext_thick = max(2, thick - 1)
        clean, extensions = self._offset_parallel_pairs(clean, gap, head_size)
        moved = {e[0] for e in extensions}

        # What a head must keep clear of: the other measurements' lines, every
        # dot but its own, and the heads placed before it. Straight legs start
        # a dot's radius out from each point, since the dot hides that part.
        leg_polys = []
        for i, (pts, _, kind) in enumerate(clean):
            if kind == 'dots':
                continue
            seq = pts + [pts[0]] if kind == 'closed' else pts
            for p, q in zip(seq, seq[1:]):
                poly = _segment_poly(p, q, thick / 2 + 1, trim=dot_r if kind == 'line' else 0)
                if len(poly):
                    leg_polys.append((i, poly))
        for i, point, end, _ in extensions:
            poly = _segment_poly(point, end, ext_thick / 2 + 1, trim=dot_r)
            if len(poly):
                leg_polys.append((i, poly))
        dot_polys = [(d, cv2.ellipse2Poly(d, (dot_r + 1, dot_r + 1), 0, 0, 360, 30).astype(np.float32))
                     for d in self._placed_dots]

        placed_heads = self._placed_heads = []
        head_tips = {}  # (path index, line end) -> where that end's head tip landed
        lines = []
        # Heads at measured points go first and ignore the moved pairs' lines
        # and extensions; a moved pair's heads come last and make way. Trouser
        # D090, moved just above D140, sat its left end and extension right
        # where D110's head belongs, and pushed that head 27 px up D110, away
        # from the crotch point it marks.
        order = [i for i in range(len(clean)) if i not in moved] + sorted(moved)
        for i in order:
            pts, _, kind = clean[i]
            if kind == 'dots':
                continue
            if kind == 'closed':
                lines.append((pts, True))
                continue
            line = list(pts)
            for from_end in (False, True):
                seq = line[::-1] if from_end else line
                end = seq[0]
                obstacles = [poly for j, poly in leg_polys if j != i and (i in moved or j not in moved)]
                obstacles += [poly for d, poly in dot_polys if math.dist(d, end) >= dot_r * 2]
                obstacles += [tri.astype(np.float32) for tri in placed_heads]
                obstacles = [o for o in obstacles if _poly_near(o, end, reach + head_size)]
                # A moved pair's end has no dot, only its extension line, which
                # the head's tip touches, as on a drawing.
                inset = ext_thick // 2 + 1 if i in moved else head_inset
                # A curve's head sits on the curve itself (see _curve_head).
                head = self._place_head(end, seq[1], inset, obstacles,
                                        curve=seq if kind == 'curve' else None)
                if head is None:
                    continue
                placed_heads.append(head[0])
                head_tips[(i, end)] = tuple(int(v) for v in head[0][0])
                # Drop the stretch the head and its gap cover, so no line runs
                # into the gap before the dot. Along the curve for a curve: a
                # straight-line cut kept points of a tight bend that the head
                # had already passed.
                if kind == 'curve':
                    walked = 0.0
                    keep = len(seq) - 1
                    for n in range(1, len(seq)):
                        walked += math.dist(seq[n - 1], seq[n])
                        if walked > head[2]:
                            keep = n
                            break
                else:
                    cut = math.dist(end, head[1])
                    keep = next((n for n in range(1, len(seq)) if math.dist(end, seq[n]) > cut), len(seq) - 1)
                seq = [head[1]] + seq[keep:]
                line = seq[::-1] if from_end else seq
            lines.append((line, False))

        # A moved pair's head that had to slide back to clear a crowded point
        # (trouser D090's at the crotch, beside D110's head) left its extension
        # line ending on empty line ~13 px short of it. Such an extension runs
        # to the tip instead, slanted, so it still meets its own arrow.
        extensions = [(i, point, head_tips[(i, end)], False)
                      if (i, end) in head_tips and math.dist(head_tips[(i, end)], end) > ext_thick + 2
                      else (i, point, end, overshoot)
                      for i, point, end, overshoot in extensions]

        # Extension lines run from under each dot to a little past the moved
        # line, as drawing convention has it; a slanted one stops at the tip.
        ext_lines = []
        for _, point, end, overshoot in extensions:
            length = math.dist(point, end)
            over = (thick + 2) / length if length and overshoot else 0
            ext_lines.append((point, (int(round(end[0] + (end[0] - point[0]) * over)),
                                      int(round(end[1] + (end[1] - point[1]) * over)))))

        # Extension lines are dashed, as on a drawing, so they read as leaders
        # joining a moved line to its points rather than as part of the
        # measurement. Short dashes: an extension is often only ~15 px long and
        # still needs two or three of them to read as dashed. The gap must beat
        # the outline's round caps (half its width at each end) or it fills in.
        ext_dashes = [seg for p, q in ext_lines
                      for seg in _dash_segments(p, q, ext_thick + 4, ext_thick + 4, skip=dot_r)]
        for p, q in ext_dashes:
            cv2.line(image, p, q, outline_color, ext_thick + 2, cv2.LINE_AA)
        for line, closed in lines:
            cv2.polylines(image, [np.array(line, np.int32)], closed, outline_color, thick + 2, cv2.LINE_AA)
        for tri in placed_heads:
            cv2.polylines(image, [tri], True, outline_color, 2, cv2.LINE_AA)
        for p, q in ext_dashes:
            cv2.line(image, p, q, line_color, ext_thick, cv2.LINE_AA)
        for line, closed in lines:
            cv2.polylines(image, [np.array(line, np.int32)], closed, line_color, thick, cv2.LINE_AA)
        for tri in placed_heads:
            cv2.fillPoly(image, [tri], line_color, cv2.LINE_AA)
        # Points in their own colour, so where each measurement starts and stops
        # stands out from the lines running into it.
        point_color = self._resolve_color(dot_color, self.point_color_bgr)
        for p in self._placed_dots:
            cv2.circle(image, p, dot_r, point_color, -1, cv2.LINE_AA)
            cv2.circle(image, p, dot_r, ring_color, 1, cv2.LINE_AA)

        # Labels keep off the dots and the extension lines (sampled every few
        # px), so every measured point stays visible.
        keep_clear = list(self._placed_dots)
        for p, q in ext_lines:
            steps = max(1, int(math.dist(p, q) // 3))
            keep_clear += [(p[0] + (q[0] - p[0]) * n / steps, p[1] + (q[1] - p[1]) * n / steps)
                           for n in range(steps + 1)]
        for pts, label, kind in clean:
            if not label or kind == 'dots':
                continue
            anchor = self._path_label_anchor(label, pts, kind, keep_clear, dot_r)
            self._draw_path_label(image, label, anchor, line_color, label_bg)
        return image

    def _resolve_color(self, color, default_bgr):
        """A palette name or BGR tuple as BGR; None or an unknown name gives `default_bgr`."""
        if color is None:
            return default_bgr
        if isinstance(color, str):
            return self.colors.get(color, default_bgr)
        return tuple(color)

    def _offset_parallel_pairs(self, clean, gap, pull):
        """Move each straight pair that lies along another line `gap` px clear of it.

        Returns (paths, extensions): the paths with those pairs moved, and
        (path index, measured point, moved end) for each extension line.
        Only a two-point 'line' moves; shifting one leg of a V would break the
        V. It is checked against every V and every pair before it, so of two
        clashing pairs the later one moves. Curves are left out: their short
        segments would count as sharing a third of their length with almost
        any line that runs beside them.

        The pair moves away from the line it clashes with, far enough that even
        a line crossing it ends up `gap` clear, and is checked again after the
        move (a few times at most) in case the move put it on a third line.

        An extension line that would lie along another measurement's line is
        lost in it: panty D53 moves sideways off D61, so both its extension
        lines ran along the waistband (AAP) and the gusset seam (AAN), and its
        points could not be told apart from D61's. That end of the moved pair
        is pulled `pull` px back along the pair, so its extension line runs at
        a slant from the point to the arrow tip, clear of the line it crossed.
        Each extension is (path index, measured point, moved end, overshoot):
        overshoot is False for a slanted one, which stops at the arrow tip.
        """
        max_sin = math.sin(math.radians(10))
        # An extension this close to another line reads as part of it.
        hide = max(3, self.arrow_thickness + 1)
        out = list(clean)
        extensions = []
        for i, (pts, label, kind) in enumerate(clean):
            if kind != 'line' or len(pts) != 2:
                continue
            refs = [seg for j, (other, _, other_kind) in enumerate(out)
                    if j != i and other_kind == 'line' and (len(other) > 2 or j < i)
                    for seg in zip(other, other[1:])]
            p, q = pts
            for _ in range(3):
                clash = next((c for c in (_parallel_clash(p, q, r, s, max_sin, gap) for r, s in refs)
                              if c is not None), None)
                if clash is None:
                    break
                length = math.dist(p, q)
                nx, ny = -(q[1] - p[1]) / length, (q[0] - p[0]) / length
                side = -1.0 if sum(clash) > 0 else 1.0
                shift = side * (gap + max(0.0, side * clash[0], side * clash[1]))
                p = (int(round(p[0] + nx * shift)), int(round(p[1] + ny * shift)))
                q = (int(round(q[0] + nx * shift)), int(round(q[1] + ny * shift)))
            if (p, q) == (pts[0], pts[1]):
                continue
            others = []
            for j, (other, _, other_kind) in enumerate(out):
                if j != i and other_kind != 'dots':
                    seq = other + [other[0]] if other_kind == 'closed' else other
                    others += list(zip(seq, seq[1:]))
            ends = [p, q]
            for n, point in enumerate(pts):
                end, far = ends[n], ends[1 - n]
                hidden = any(_parallel_clash(point, end, r, s, max_sin, hide) is not None for r, s in others)
                span = math.dist(end, far)
                if hidden and span >= 1:
                    step = min(pull, span / 4) / span
                    ends[n] = (int(round(end[0] + (far[0] - end[0]) * step)),
                               int(round(end[1] + (far[1] - end[1]) * step)))
                extensions.append((i, point, ends[n], not hidden))
            out[i] = (ends, label, kind)
        return out, extensions

    def _place_head(self, end, neighbour, inset, obstacles, curve=None):
        """The head at `end`, slid back along its line until it clears `obstacles`.

        Steps 2 px at a time up to two head lengths (or a third of the leg).
        When nothing is fully clear (two measurements arriving almost
        parallel), the position with the least overlap wins, so a crowded head
        is still drawn rather than dropped. The cap keeps that case honest: a
        longer slide found clear space eventually, but left the head floating
        so far from its point that it read as belonging to another code.

        With `curve` (a polyline starting at `end`), the head is placed and
        slid along the curve instead (_curve_head).
        """
        step = 2
        if curve is not None:
            length = sum(math.dist(p, q) for p, q in zip(curve, curve[1:]))
        else:
            length = math.dist(end, neighbour)
        max_inset = min(inset + 2 * self.fixed_tip_size * 1.25, length / 3)
        best = None
        while True:
            if curve is not None:
                head = self._curve_head(curve, inset, length)
            else:
                head = self._path_head(end, neighbour, inset)
            if head is None:
                return best[1] if best else None
            # Tested grown by a couple of pixels: two heads that merely don't
            # touch still merge into one blob once anti-aliased.
            tri = _grow_triangle(head[0].astype(np.float32), 3.0)
            overlap = sum(_poly_overlap(tri, obstacle) for obstacle in obstacles)
            if best is None or overlap < best[0]:
                best = (overlap, head)
            if overlap <= 0.5 or inset + step > max_inset:
                return best[1]
            inset += step

    def _path_head(self, end, neighbour, inset):
        """Triangular head pointing out through `end`, its tip `inset` px short of it.

        Returns (triangle, line_end), where line_end is where the line should
        stop: inside the head, so the line's round cap never pokes past the tip.
        None when the leg is too short to fit a head.
        """
        length = math.dist(end, neighbour)
        if length < 1:
            return None
        ux, uy = (end[0] - neighbour[0]) / length, (end[1] - neighbour[1]) / length
        inset = min(inset, length / 3)
        # A solid head reads smaller than an open one of the same length.
        size = min(self.fixed_tip_size * 1.25, length / 2)
        half = size * 0.45
        tip = (end[0] - ux * inset, end[1] - uy * inset)
        base = (tip[0] - ux * size, tip[1] - uy * size)
        tri = np.array([[tip[0], tip[1]],
                        [base[0] - uy * half, base[1] + ux * half],
                        [base[0] + uy * half, base[1] - ux * half]])
        line_end = (int(round(tip[0] - ux * size * 0.5)), int(round(tip[1] - uy * size * 0.5)))
        return np.round(tri).astype(np.int32), line_end

    def _curve_head(self, curve, inset, length):
        """Like _path_head, but with the head lying on the polyline `curve` from its start.

        The tip is `inset` px along the curve and the base a head's length
        further, so the head points along the stretch of curve it covers. It
        used to point at a point ~45 px along the curve instead, and where the
        edge bends within that (a high-waist panty's leghole running down the
        leg) the straight line to it cut inside the bend: the head sat a few
        px inside its own line, turned off it. Curves are simplified before
        drawing, so the pixel jitter that far look-ahead avoided is gone.

        Returns (triangle, line_end, along), `along` being line_end's distance
        along the curve, for trimming the line. None when the curve is too
        short to fit a head.
        """
        if length < 1:
            return None
        inset = min(inset, length / 3)
        size = min(self.fixed_tip_size * 1.25, length / 2)
        tip = _point_along(curve, inset)
        base = _point_along(curve, inset + size)
        span = math.dist(tip, base)
        if span < 1:
            return None
        ux, uy = (tip[0] - base[0]) / span, (tip[1] - base[1]) / span
        half = size * 0.45
        tri = np.array([[tip[0], tip[1]],
                        [base[0] - uy * half, base[1] + ux * half],
                        [base[0] + uy * half, base[1] - ux * half]])
        along = inset + size * 0.5
        lx, ly = _point_along(curve, along)
        return np.round(tri).astype(np.int32), (int(round(lx)), int(round(ly))), along

    def _path_label_metrics(self, text):
        """Font and box size of a dimension-style label:
        (font, scale, weight, pad_x, pad_y, cap_h, box_w, box_h)."""
        # OpenCV's built-in DUPLEX face: double-stroked, so it reads bold at
        # label size without shipping a font file or a PIL render per label.
        font = cv2.FONT_HERSHEY_DUPLEX
        fs = self.label_text_size * 0.73
        weight = max(1, int(round(fs * 1.8)))
        pad_x = max(2, int(round(5 * self.style['label_box_scale'])))
        pad_y = max(1, int(round(3 * self.style['label_box_scale'])))
        (tw, _), baseline = cv2.getTextSize(text, font, fs, weight)
        # Box height from the cap height, so every code's box is the same size;
        # only a code_name with descenders (e.g. "Leg opening") grows it.
        (_, cap_h), _ = cv2.getTextSize('H', font, fs, weight)
        descent = baseline if any(c in 'gjpqy' for c in text) else 0
        return font, fs, weight, pad_x, pad_y, cap_h, tw + 2 * pad_x, cap_h + descent + 2 * pad_y

    def _path_label_anchor(self, text, pts, kind, keep_clear, margin):
        """Where on its own path a label's box covers none of `keep_clear`.

        Tried from the middle outwards along the path (along the longest leg
        for a 'line'), then just beside the path's middle on either side, and
        the middle itself when nowhere is clear. The AAP label sat at the
        waistband's middle and the AAN label at the gusset seam's middle,
        which is exactly where panty D61 and D53 start, and hid their dots and
        extension lines. A brief's gusset seam is too short for its label to
        clear its end dots and D53's anywhere along it, hence the fallback
        beside it.
        """
        if kind == 'line':
            # On the longest leg: the short leg of a lopsided V is often
            # crowded by the neighbouring measurement.
            p, q = max(zip(pts, pts[1:]), key=lambda leg: math.dist(*leg))

            def at(f):
                return (int(round(p[0] + (q[0] - p[0]) * f)), int(round(p[1] + (q[1] - p[1]) * f)))
        else:
            seq = pts + [pts[0]] if kind == 'closed' else pts
            total = sum(math.dist(a, b) for a, b in zip(seq, seq[1:]))

            def at(f):
                x, y = _point_along(seq, total * f)
                return (int(round(x)), int(round(y)))

        *_, bw, bh = self._path_label_metrics(text)
        half_w, half_h = bw / 2 + margin, bh / 2 + margin

        def clear(c):
            return not any(abs(k[0] - c[0]) < half_w and abs(k[1] - c[1]) < half_h for k in keep_clear)

        for f in (0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74):
            if clear(at(f)):
                return at(f)

        # Beside the middle, square to the path there: far enough that the
        # box edge clears the line by `margin` (a box's reach along the normal
        # is half its width times |nx| plus half its height times |ny|).
        mid, a, b = at(0.5), at(0.45), at(0.55)
        length = math.dist(a, b)
        if length >= 1:
            nx, ny = -(b[1] - a[1]) / length, (b[0] - a[0]) / length
            reach = bw / 2 * abs(nx) + bh / 2 * abs(ny) + margin
            for side in (1, -1):
                c = (int(round(mid[0] + nx * reach * side)), int(round(mid[1] + ny * reach * side)))
                if clear(c):
                    return c
        return mid

    def _draw_path_label(self, image, text, center, text_color, bg_color):
        """Small dark box with bold text in the line colour, centred on `center`.

        The box sits on the line rather than beside it: it is small enough to
        hide only a few pixels of line, and a label beside its line was often
        closer to the neighbouring measurement than to its own.
        """
        img_h, img_w = image.shape[:2]
        font, fs, weight, pad_x, pad_y, cap_h, bw, bh = self._path_label_metrics(text)
        bx1 = int(min(max(0, center[0] - bw // 2), max(0, img_w - bw)))
        by1 = int(min(max(0, center[1] - bh // 2), max(0, img_h - bh)))
        bx1, by1, bx2, by2 = self._nudge_label(bx1, by1, bx1 + bw, by1 + bh)
        by2 = min(by2, img_h)
        by1 = max(0, by2 - bh)
        self._placed_labels.append((bx1, by1, bx2, by2))
        cv2.rectangle(image, (bx1, by1), (bx2 - 1, by2 - 1), bg_color, -1)
        cv2.putText(image, text, (bx1 + pad_x, by1 + pad_y + cap_h), font, fs,
                    text_color, weight, cv2.LINE_AA)

    def draw_curved_measurement(self, image, curve_points, label, color='cyan',
                               text_color='white', line_thickness=None, closed=False):
        """
        Draw a curved measurement along a series of points (e.g., contour arc).

        Args:
            image (np.ndarray): Image to draw on
            curve_points (list): List of points [(x, y), ...] forming the curve
            label (str): Measurement label text
            color (str): Color name for the curve
            text_color (str): Color name for the text
            line_thickness (int): Thickness of the curve line
            closed (bool): Treat the curve as a closed loop (e.g. a leghole
                circumference). When True the path is connected end-to-start and
                no start/end arrow heads are drawn, since a loop has no ends.

        Returns:
            np.ndarray: Annotated image
        """
        if curve_points is None or len(curve_points) < 2:
            return image

        # Smooth noisy contour paths for cleaner visual output.
        if len(curve_points) > 20:
            pts_for_smooth = np.array(curve_points, dtype=np.int32).reshape(-1, 1, 2)
            approx = cv2.approxPolyDP(pts_for_smooth, epsilon=1.5, closed=closed)
            if approx is not None and len(approx) >= 2:
                curve_points = [tuple(map(int, p[0])) for p in approx]

        curve_color = self.colors.get(color, self.colors['cyan'])
        txt_color = self.colors.get(text_color, self.colors['white'])
        outline_color = self.colors['black']
        thickness = line_thickness or self.arrow_thickness

        # Convert to numpy array for polylines
        points_array = np.array(curve_points, dtype=np.int32)

        # Draw outline curve first (thicker, black)
        cv2.polylines(image, [points_array], closed, outline_color, self.arrow_outline_thickness, lineType=cv2.LINE_AA)
        # Draw main curve (thinner, colored)
        cv2.polylines(image, [points_array], closed, curve_color, thickness, lineType=cv2.LINE_AA)

        # Draw custom arrow heads at both ends (open arcs only; a closed loop has none)
        if not closed and len(curve_points) >= 2:
            start_pt = (int(curve_points[0][0]), int(curve_points[0][1]))
            end_pt = (int(curve_points[-1][0]), int(curve_points[-1][1]))
            
            # Use a multi-point tangent for stable, outward arrow directions.
            tangent_step = min(4, len(curve_points) - 1)
            start_ref = curve_points[tangent_step]
            end_ref = curve_points[-(tangent_step + 1)]
            start_angle = np.arctan2(start_pt[1] - int(start_ref[1]),
                                     start_pt[0] - int(start_ref[0]))
            end_angle = np.arctan2(end_pt[1] - int(end_ref[1]),
                                   end_pt[0] - int(end_ref[0]))
            
            self._draw_arrow_head(image, start_pt, start_angle, self.fixed_tip_size, curve_color, outline_color)
            self._draw_arrow_head(image, end_pt, end_angle, self.fixed_tip_size, curve_color, outline_color)
        
        # Anchor the label at the curve midpoint, offset perpendicular to the
        # local tangent so the box clears the drawn curve.
        mid_idx = len(curve_points) // 2
        mid_x = int(curve_points[mid_idx][0])
        mid_y = int(curve_points[mid_idx][1])
        a = curve_points[max(0, mid_idx - 1)]
        b = curve_points[min(len(curve_points) - 1, mid_idx + 1)]
        dx = int(b[0]) - int(a[0])
        dy = int(b[1]) - int(a[1])
        length = np.sqrt(dx*dx + dy*dy)
        perp_dir = (-dy / length, dx / length) if length > 0 else None

        self._draw_text_with_background(image, label, (mid_x, mid_y), txt_color,
                                        perp_dir=perp_dir)
        
        return image

    def draw_contour_measurement(self, image, mask, point1, point2, label, 
                                mode='shortest', color='magenta', text_color='white'):
        """
        Draw a measurement along a contour path between two points.
        Uses pathfinding on the mask to find the contour route.
        
        Args:
            image (np.ndarray): Image to draw on
            mask (np.ndarray): Binary mask of the garment
            point1 (tuple): Starting point (x, y)
            point2 (tuple): Ending point (x, y)
            label (str): Measurement label text
            mode (str): 'shortest' or 'longest' path along contour
            color (str): Color name for the path
            text_color (str): Color name for the text
            
        Returns:
            np.ndarray: Annotated image
        """
        if point1 is None or point2 is None or mask is None:
            return image
        
        # Find contour path between the two points
        contour_path = self._find_contour_path(mask, point1, point2, mode)
        
        if contour_path is not None and len(contour_path) > 0:
            return self.draw_curved_measurement(image, contour_path, label, color, text_color)
        else:
            # Fallback to linear measurement if contour path not found
            return self.draw_linear_measurement(image, point1, point2, label, color, text_color)

    def draw_contour_line(self, image, contour_points, label, color='red', 
                         text_color='white'):
        """
        Draw a contour line (used in jacket measurements for sleeve contours).
        
        Args:
            image (np.ndarray): Image to draw on
            contour_points (np.ndarray or list): Array of contour points
            label (str): Measurement label text
            color (str): Color name for the contour
            text_color (str): Color name for the text
            
        Returns:
            np.ndarray: Annotated image
        """
        if contour_points is None or len(contour_points) < 2:
            return image
        
        line_color = self.colors.get(color, self.colors['red'])
        txt_color = self.colors.get(text_color, self.colors['white'])
        
        # Convert to proper format
        if isinstance(contour_points, np.ndarray):
            points = contour_points.reshape(-1, 2)
        else:
            points = np.array(contour_points).reshape(-1, 2)
        
        # Draw the contour line
        for i in range(len(points) - 1):
            p1 = tuple(points[i].astype(int))
            p2 = tuple(points[i + 1].astype(int))
            cv2.line(image, p1, p2, line_color, self.arrow_thickness)
        
        # Draw label at midpoint
        mid_idx = len(points) // 2
        mid_point = tuple(points[mid_idx].astype(int))
        self._draw_text_with_background(image, label, mid_point, txt_color)
        
        return image

    def _find_contour_path(self, mask, start_point, end_point, mode='shortest'):
        """
        Find a path along the contour between two points.
        
        Args:
            mask (np.ndarray): Binary mask
            start_point (tuple): Starting point (x, y)
            end_point (tuple): Ending point (x, y)
            mode (str): 'shortest' or 'longest'
            
        Returns:
            list: List of points forming the path, or None if not found
        """
        try:
            # Find contours in the mask
            contours, _ = cv2.findContours(mask.astype(np.uint8), 
                                          cv2.RETR_EXTERNAL, 
                                          cv2.CHAIN_APPROX_NONE)
            
            if len(contours) == 0:
                return None
            
            # Get the largest contour
            main_contour = max(contours, key=cv2.contourArea)
            contour_points = main_contour.reshape(-1, 2)
            
            # Find closest contour points to start and end
            start_distances = distance.cdist([start_point], contour_points)[0]
            end_distances = distance.cdist([end_point], contour_points)[0]
            
            start_idx = np.argmin(start_distances)
            end_idx = np.argmin(end_distances)
            
            # Extract path between indices
            if start_idx <= end_idx:
                path1 = contour_points[start_idx:end_idx+1]
                path2 = np.vstack([contour_points[end_idx:], contour_points[:start_idx+1]])
            else:
                path1 = contour_points[end_idx:start_idx+1][::-1]
                path2 = np.vstack([contour_points[start_idx:], contour_points[:end_idx+1]])
            
            # Calculate path lengths
            len1 = sum(np.linalg.norm(path1[i+1] - path1[i]) 
                      for i in range(len(path1)-1))
            len2 = sum(np.linalg.norm(path2[i+1] - path2[i]) 
                      for i in range(len(path2)-1))
            
            # Return path based on mode
            if mode == 'shortest':
                return path1.tolist() if len1 <= len2 else path2.tolist()
            else:
                return path2.tolist() if len2 >= len1 else path1.tolist()
                
        except Exception as e:
            logger.exception(f"Error finding contour path: {e}")
            return None

    def _draw_arrow_head(self, image, point, angle, size, arrow_color, outline_color):
        """
        Draw custom arrow head with black outline (legacy style).
        
        Args:
            image: Image to draw on
            point: Point where arrow head is drawn (x, y)
            angle: Angle of arrow in radians
            size: Size of arrow head
            arrow_color: Color for arrow
            outline_color: Color for outline
        """
        # Calculate arrow head points at 30-degree angles
        angle_left = angle + np.pi / 6
        angle_right = angle - np.pi / 6
        
        pt1 = (int(point[0] - size * np.cos(angle_left)),
               int(point[1] - size * np.sin(angle_left)))
        pt2 = (int(point[0] - size * np.cos(angle_right)),
               int(point[1] - size * np.sin(angle_right)))
        
        # Draw outline first (thicker, black)
        cv2.line(image, point, pt1, outline_color, self.arrow_outline_thickness, lineType=cv2.LINE_AA)
        cv2.line(image, point, pt2, outline_color, self.arrow_outline_thickness, lineType=cv2.LINE_AA)
        
        # Draw arrow head (thinner, colored)
        cv2.line(image, point, pt1, arrow_color, self.arrow_thickness, lineType=cv2.LINE_AA)
        cv2.line(image, point, pt2, arrow_color, self.arrow_thickness, lineType=cv2.LINE_AA)

    def draw_angle_annotation(self, image, vertex, point_on_line, angle_degrees, label,
                              color=None, text_color='white', arc_radius=None,
                              dimension=False):
        """
        Draw an angle annotation with a horizontal reference line, an arc,
        and a degree label — similar to a protractor reading.

        The arc sweeps from horizontal (0°) to the line vertex→point_on_line,
        taking the shorter sweep.

        Args:
            image (np.ndarray): Image to draw on.
            vertex (tuple): The vertex of the angle (x, y) — where the arc is centred.
            point_on_line (tuple): A point on the angled line (x, y).
            angle_degrees (float): The angle value to display (absolute degrees).
            label (str): Text label, e.g. "P0293".
            color (str): Colour name for arc and dashed reference line. None
                gives the operator's arrow_color in the dimension style (so the
                angle matches the paths drawn beside it), yellow otherwise.
            text_color (str): Colour name for the label text.
            arc_radius (int|None): Radius of the arc in pixels (auto-scaled if None).
            dimension (bool): Draw to match draw_measurement_paths: a thin line
                with a 1 px dark outline, and the dimension-style label just
                outside the arc.

        Returns:
            np.ndarray: Annotated image.
        """
        if vertex is None or point_on_line is None:
            return image

        import math as _math

        vx, vy = int(vertex[0]), int(vertex[1])
        px, py = int(point_on_line[0]), int(point_on_line[1])

        arc_color = self._resolve_color(color, self.arrow_color_bgr if dimension else self.colors['yellow'])
        # Dimension style takes the same near-black outline as its paths.
        outline_color = (20, 20, 20) if dimension else self.colors['black']

        # Auto-scale arc radius to ~30% of the segment length.
        seg_len = _math.sqrt((px - vx) ** 2 + (py - vy) ** 2)
        if arc_radius is None:
            arc_radius = max(30, min(int(seg_len * 0.30), 120))

        # cv2.ellipse: 0° = right (+x), angles increase CLOCKWISE in image coords.
        # Line angle in image coords (atan2 with y-down already matches cv2 convention).
        line_angle = _math.degrees(_math.atan2(py - vy, px - vx))

        # Horizontal reference toward point_on_line's side.
        ref_angle = 0.0 if px >= vx else 180.0

        # Normalise to [0, 360)
        line_angle_n = line_angle % 360
        ref_angle_n = ref_angle % 360

        # Pick the shorter arc (clockwise from one to the other).
        cw_diff = (line_angle_n - ref_angle_n) % 360   # clockwise ref→line
        ccw_diff = (ref_angle_n - line_angle_n) % 360   # clockwise line→ref

        if cw_diff <= ccw_diff:
            start_angle = ref_angle_n
            end_angle = ref_angle_n + cw_diff
        else:
            start_angle = line_angle_n
            end_angle = line_angle_n + ccw_diff

        # --- Place label first (so arc/dashes draw on top of the background) ---
        mid_angle_rad = _math.radians((start_angle + end_angle) / 2.0)
        if dimension:
            # Beside the arc it reads: the legacy offset (arc_radius - 350) put
            # the label a few hundred px across the garment, detached from it.
            label_r = arc_radius + 16
            lx = int(vx + label_r * _math.cos(mid_angle_rad))
            ly = int(vy + label_r * _math.sin(mid_angle_rad))
            self._draw_path_label(image, label, (lx, ly), arc_color, (20, 20, 20))
        else:
            label_r = arc_radius - 350
            lx = int(vx + label_r * _math.cos(mid_angle_rad))
            ly = int(vy + label_r * _math.sin(mid_angle_rad))
            self._draw_text_with_background(image, label, (lx, ly), text_color, 'black')

        thin = max(1, self.arrow_thickness - 1) if dimension else max(2, self.arrow_thickness - 1)
        outline_w = thin + 2 if dimension else self.arrow_thickness + 2

        # --- Draw dashed horizontal reference line ---
        dash_len = 12
        gap_len = 8
        h_dir = 1 if px >= vx else -1
        h_extent = int(arc_radius * 1.5)
        x_cursor = 0
        while x_cursor < h_extent:
            x_start = vx + h_dir * x_cursor
            x_end = vx + h_dir * min(x_cursor + dash_len, h_extent)
            cv2.line(image, (x_start, vy), (x_end, vy),
                     outline_color, outline_w, cv2.LINE_AA)
            cv2.line(image, (x_start, vy), (x_end, vy),
                     arc_color, thin, cv2.LINE_AA)
            x_cursor += dash_len + gap_len

        # --- Draw the arc ---
        cv2.ellipse(image, (vx, vy), (arc_radius, arc_radius),
                    0, start_angle, end_angle,
                    outline_color, outline_w, cv2.LINE_AA)
        cv2.ellipse(image, (vx, vy), (arc_radius, arc_radius),
                    0, start_angle, end_angle,
                    arc_color, thin, cv2.LINE_AA)

        return image

    def clear_labels(self):
        """Reset placed label tracking for a new annotation session."""
        self._placed_labels = []
        self._placed_dots = []
        self._placed_heads = []

    def _nudge_label(self, x1, y1, x2, y2):
        """Shift label rect vertically until it no longer overlaps any placed label."""
        for _ in range(8):
            overlap = False
            for (px1, py1, px2, py2) in self._placed_labels:
                if x1 < px2 and x2 > px1 and y1 < py2 and y2 > py1:
                    overlap = True
                    shift = py2 - y1 + 4
                    y1 += shift
                    y2 += shift
                    break
            if not overlap:
                break
        return x1, y1, x2, y2

    def _draw_text_with_background(self, image, text, position, text_color='white',
                                   bg_color='black', font_scale=None, thickness=None,
                                   perp_dir=None):
        """
        Draw text with a background rectangle for better visibility.

        Args:
            image (np.ndarray): Image to draw on
            text (str): Text to draw
            position (tuple): Text position (x, y). When ``perp_dir`` is given this
                is treated as a point lying ON the measuring line.
            text_color (str): Color name for text
            bg_color (str): Color name for background
            font_scale (float): Font scale (uses label_text_size if None)
            thickness (int): Text thickness
            perp_dir (tuple): Optional unit vector (px, py) perpendicular to the
                measuring line. When provided, the label box is pushed fully clear
                of the line (scaled to the box size and orientation) so the label
                never overlaps the line. When None, it stays centered on position.

        Returns:
            np.ndarray: Image with text drawn
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = font_scale or self.label_text_size
        thickness = thickness or self.font_weight  # Use bold font weight

        txt_color = self.colors.get(text_color, self.colors['white'])
        background_color = self.colors.get(bg_color, self.colors['black'])

        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )

        # Box half-extents relative to its center.
        x, y = position
        padding = self.label_padding
        box_half_w = text_width // 2 + padding
        box_half_h = (text_height + baseline) // 2 + padding

        # When a perpendicular direction is given, push the box off the line so it
        # never overlaps the measuring line, regardless of font size or line angle.
        # Clearance = the box's extent along the perpendicular (its support
        # function) plus the line half-width and a small gap.
        cx, cy = x, y
        if perp_dir is not None:
            px, py = perp_dir
            margin = self.arrow_outline_thickness // 2 + 8
            shift = abs(px) * box_half_w + abs(py) * box_half_h + margin
            h, w = image.shape[:2]

            def overflow(sign):
                ccx = x + sign * px * shift
                ccy = y + sign * py * shift
                return max(0, box_half_w - ccx) + max(0, ccx + box_half_w - w) + \
                       max(0, box_half_h - ccy) + max(0, ccy + box_half_h - h)

            # Prefer the default side; flip only if the other side fits better
            # (e.g. measurements near the top/edge of the frame).
            sign = 1 if overflow(1) <= overflow(-1) else -1
            cx = int(x + sign * px * shift)
            cy = int(y + sign * py * shift)

        # Calculate background rectangle coordinates (centered on cx, cy)
        rect_x1 = cx - text_width // 2 - padding
        rect_y1 = cy - text_height // 2 - padding
        rect_x2 = cx + text_width // 2 + padding
        rect_y2 = cy + text_height // 2 + padding + baseline
        
        # Nudge to avoid overlapping previously placed labels
        rect_x1, rect_y1, rect_x2, rect_y2 = self._nudge_label(
            rect_x1, rect_y1, rect_x2, rect_y2
        )
        self._placed_labels.append((rect_x1, rect_y1, rect_x2, rect_y2))
        
        # Draw background rectangle
        cv2.rectangle(image, (rect_x1, rect_y1), (rect_x2, rect_y2), 
                     background_color, -1)
        
        # Draw text (centered in nudged rect)
        text_x = rect_x1 + padding
        text_y = rect_y2 - padding - baseline
        cv2.putText(image, text, (text_x, text_y), font, font_scale, txt_color, 
                   thickness, cv2.LINE_AA)
        
        return image

    def draw_keypoint(self, image, point, label=None, color='red', radius=8):
        """
        Draw a single keypoint with optional label.
        
        Args:
            image (np.ndarray): Image to draw on
            point (tuple): Point coordinates (x, y)
            label (str): Optional label text
            color (str): Color name
            radius (int): Circle radius
            
        Returns:
            np.ndarray: Annotated image
        """
        if point is None:
            return image
        
        pt = (int(point[0]), int(point[1]))
        point_color = self.colors.get(color, self.colors['red'])
        
        # Draw filled circle
        cv2.circle(image, pt, radius, point_color, -1)
        # Draw outer circle
        cv2.circle(image, pt, radius + 3, point_color, 2)
        
        # Draw label if provided
        if label:
            label_pos = (pt[0] + radius + 5, pt[1])
            self._draw_text_with_background(image, label, label_pos, 'white', 'black',
                                          font_scale=0.8 * self.style['text_scale'])
        
        return image

    def draw_multiple_keypoints(self, image, keypoints_dict, color='blue'):
        """
        Draw multiple keypoints from a dictionary.
        
        Args:
            image (np.ndarray): Image to draw on
            keypoints_dict (dict): Dictionary of keypoint names to coordinates
            color (str): Color name for all keypoints
            
        Returns:
            np.ndarray: Annotated image
        """
        for name, point in keypoints_dict.items():
            if point is not None and point != (None, None):
                self.draw_keypoint(image, point, name, color)
        
        return image        


# ============================================================================
# SHARED ANNOTATION OUTPUT SETTINGS
# ============================================================================
# Annotated images are browser-facing previews, not measurement data, so every
# garment renders them at the same width and JPEG quality no matter what
# capture resolution it measures at. Jacket and t-shirt already did this
# inline; these helpers are the shared version the other garments use.

ANNOTATION_MAX_WIDTH = 768
ANNOTATION_JPEG_QUALITY = 70


def annotation_scale(image, max_width=ANNOTATION_MAX_WIDTH):
    """Factor that brings `image` down to the shared annotation width (<= 1.0)."""
    width = image.shape[1] if image is not None and image.ndim >= 2 else 0
    if not width:
        return 1.0
    return min(1.0, max_width / float(width))


def downscale_for_annotation(image, max_width=ANNOTATION_MAX_WIDTH,
                             interpolation=cv2.INTER_AREA):
    """Return (canvas, scale): a fresh image at the shared annotation width.

    Keypoints are still in full-resolution coordinates, so the caller must run
    every point through `scale_point`/`scale_points` with the returned factor
    before drawing. Always returns a new array, so annotating never mutates the
    image the measurements were taken from.
    """
    scale = annotation_scale(image, max_width)
    if scale < 1.0:
        h, w = image.shape[:2]
        canvas = cv2.resize(image, (int(w * scale), int(h * scale)),
                            interpolation=interpolation)
    else:
        canvas = image.copy()
    return canvas, scale


def scale_point(point, scale):
    """Scale one (x, y) point onto the annotation canvas. None passes through."""
    if point is None:
        return None
    return (int(point[0] * scale), int(point[1] * scale))


def scale_points(points, scale):
    """Scale a sequence of (x, y) points, dropping None entries."""
    if points is None:
        return []
    return [scale_point(p, scale) for p in points if p is not None]


def render_annotation_preview(style=None, width=ANNOTATION_MAX_WIDTH, height=300):
    """A sample annotated image for the settings popup's live preview.

    Drawn with the real Annotation code at the shared annotation width and the
    0.7/10/3 base sizes most garments use, so what the operator sees here is
    what the next scan's annotated image will look like.
    """
    canvas = np.full((height, width, 3), 48, dtype=np.uint8)
    # A light garment-coloured block, so the amber lines and dark label boxes
    # are judged against something like the real background.
    cv2.rectangle(canvas, (int(width * 0.08), int(height * 0.12)),
                  (int(width * 0.92), int(height * 0.9)), (170, 176, 180), -1)

    annot = Annotation(label_text_size=0.7, fixed_tip_size=10, arrow_thickness=3, style=style)
    annot.clear_labels()
    curve = [
        (int(width * (0.62 + 0.24 * t)), int(height * (0.78 - 0.5 * math.sin(math.pi * t))))
        for t in np.linspace(0.0, 1.0, 24)
    ]
    # One of each kind a scan draws: a pair, a V and a traced curve.
    annot.draw_measurement_paths(canvas, [
        ([(int(width * 0.14), int(height * 0.3)), (int(width * 0.56), int(height * 0.3))], 'D47'),
        ([(int(width * 0.14), int(height * 0.5)), (int(width * 0.32), int(height * 0.8)),
          (int(width * 0.52), int(height * 0.52))], 'D140'),
        (curve, 'AAP', 'curve'),
    ])
    return canvas
