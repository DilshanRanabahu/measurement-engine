"""Trousers: front and back views.

Models used, both run by the detection engine:

==========  ====================  ==========================================
Detector    Detection engine      What it gives
==========  ====================  ==========================================
crotch      ``PoseDetection``     two keypoints: the top and the bottom of
                                  the zip fly
beltline    ``ObjectSegmentation``  the waistband mask (front view only)
==========  ====================  ==========================================

Measurement codes (the same codes the scanner app uses):

Front
    D120  waist width                  (w1 -> w3)
    D206  waistband bottom, as a V     (bl -> bm -> br)
    D130  high hip, as a V             (m1 -> m2 -> m3)
    D140  hip, as a V                  (c1 -> c2 -> c3)
    D110  front rise                   (c4 -> c5)
    D090  thigh width at the crotch    (c4 -> c6)
    D160  thigh width, upper           (thigh_p1 -> thigh_p2)
    D170  thigh width, middle          (thigh_p3 -> thigh_p4)
    D180  knee width                   (knee_p1 -> knee_p2)
    D150  inseam                       (c4 -> b2)
    D100  leg opening                  (d100_p1 -> d100_p2)
Back
    D190  back rise                    (c4 -> c5)

Landmark names: ``t1``/``t3`` are the waist corners and ``t2`` their middle;
``c4``/``c5`` the bottom and top of the fly; ``c7`` the outline point nearest
to ``c4``; ``b1``/``b2`` the hem corners of one leg; ``bl``/``bm``/``br`` the
bottom of the waistband at its left, middle and right.

Some lines sit a set distance from a landmark (the hip lines below the
waistband, the knee line below the crotch). Those distances are in pixels.
Their values are not in this file: the defaults are in ``defaults.json``
under ``garments.trousers.settings``, and a settings file can change them.

==================  ====  ================================================
Setting             Code  Meaning
==================  ====  ================================================
waist_drop_px       D120  how far below the waistband top the waist is
                          taken; 0 takes it on the top edge
high_hip_drop_px    D130  how far below the waistband bottom
hip_drop_px         D140  how far below the waistband bottom
thigh_drop_px       D160  how far below the crotch, toward the hem
mid_thigh_drop_px   D170  how far below the crotch, toward the hem
knee_drop_px        D180  how far down the inner leg from the crotch,
                          measured along the garment edge
hem_lift_px         D100  how far above the hem edge the leg opening is
                          taken; 0 takes it on the edge
==================  ====  ================================================
"""

import cv2
import numpy as np

from ..detections import best_detection, best_mask, enhance_contrast
from ..geometry import (
    clamp_point,
    closest_outline_point,
    edge_point_at_level,
    far_edge_along_angle,
    midpoint,
    move_point,
    nearest_edge_point,
    to_point,
    unit_direction,
    walk_outline,
)
from ..logger import get_logger
from ..tools import coordinate_analyzer, image_processor, mask_analyzer, roi_cropper
from .base import BaseGarment

logger = get_logger(__name__)


class Trousers(BaseGarment):
    """Finds the measurement keypoints of trousers.

    Args:
        crotch_detector: A detection engine ``PoseDetection`` loaded with the
            crotch keypoint model.
        beltline_detector: A detection engine ``ObjectSegmentation`` loaded
            with the beltline (waistband) model. Optional: without it D206 is
            left out and the hip lines D130 and D140 drop from the top of the
            waistband, so they sit a waistband's height too high. The back
            view does not use it.
        **options: The shared garment arguments: ``settings``,
            ``annotation``, ``segment_thresh`` and ``conf_threshold``. See
            ``BaseGarment``. Anything left out takes its ``defaults.json`` value.
    """

    NAME = "trousers"
    VIEWS = ("front", "back")
    REQUIRED_DETECTORS = ("crotch",)
    OPTIONAL_DETECTORS = ("beltline",)

    def __init__(self, crotch_detector, beltline_detector=None, **options):
        super().__init__({"crotch": crotch_detector, "beltline": beltline_detector}, **options)

    def _find_keypoints(self, frame, mask, bbox, contour, view):
        if view == "front":
            return self._front_keypoints(frame, mask)
        return self._back_keypoints(frame, mask)

    # ------------------------------------------------------------------
    # Front view
    # ------------------------------------------------------------------

    def _front_keypoints(self, frame, mask):
        """Find every front code. A landmark that is missing only costs the codes that need it."""
        settings = self.settings

        # Waist corners on the top edge of the waistband.
        t1, t3 = self._attempt("Waist corners", self._waist_points, mask, default=(None, None))
        t2 = midpoint(t1, t3)
        if t1 is None:
            logger.warning("Waist corners not found: D120 and the crotch crop are skipped")

        # Hem corners of one leg, and the direction that leg runs in.
        b1, b2, leg_direction = self._attempt(
            "Hem corners", self._hem_points, mask, default=(None, None, None))
        if b1 is None or b2 is None:
            logger.warning("Hem corners not found: D100, D150 and the thigh lines are skipped")
            b1 = b2 = None
        elif b1[0] < b2[0]:
            b1, b2 = b2, b1          # b1 is the right one

        # Fly bottom (c4) and top (c5) from the crotch model.
        c5, c4 = self._attempt(
            "Crotch detection", self._crotch_points, frame, t1, t3, default=(None, None))
        if c4 is None:
            c5 = None
            logger.warning("Crotch not detected: D110, D090, D150 and the thigh lines are skipped")
        c7 = closest_outline_point(mask, c4)
        fly_top = c5 if c5 is not None else t2

        # D120: the waist, taken a set drop below the top edge.
        w1, w3 = self._attempt(
            "D120 waist drop", self._waist_width_points, mask, t1, t2, t3, c4, b1,
            default=(None, None))

        # Waistband bottom from the beltline model: D206, and where the hip lines drop from.
        bl, bm, br = self._attempt(
            "Beltline detection", self._beltline_points, frame, default=(None, None, None))

        # D130 and D140: V shapes dropped straight down the fly direction.
        m1 = m2 = m3 = c1 = c2 = c3 = None
        down = self._down_direction(fly_top, c4, b1)
        if bl is not None and bm is not None and br is not None:
            anchors = (bl, bm, br)
        else:
            logger.warning("Beltline not detected: D130 and D140 drop from the waist top instead")
            anchors = (t1, fly_top, t3)
        if down is None or any(anchor is None for anchor in anchors):
            logger.warning("No hip anchors or fly direction: D130 and D140 are skipped")
        else:
            m1, m2, m3 = self._attempt(
                "D130 high hip", self._hip_v_points, mask, anchors, down,
                settings["high_hip_drop_px"], default=(None, None, None))
            c1, c2, c3 = self._attempt(
                "D140 hip", self._hip_v_points, mask, anchors, down,
                settings["hip_drop_px"], default=(None, None, None))

        # The direction widths are taken in: along the hem when it is known.
        if b1 is not None and b2 is not None:
            width_angle = coordinate_analyzer.find_angle_two_points(b2, b1)
        else:
            width_angle = self._fallback_width_angle(mask, c4, t1)

        # D090: from the fly bottom across to the outer edge of the leg.
        c6 = self._attempt("D090 outer edge", far_edge_along_angle, mask, c4, width_angle)

        # D160 and D170: across the leg, a set drop below the crotch.
        thigh_p1, thigh_p3 = self._attempt(
            "Thigh points", self._thigh_points, mask, c4, b1, t2, default=(None, None))
        thigh_p2 = self._attempt("D160 outer edge", far_edge_along_angle, mask, thigh_p1, width_angle)
        thigh_p4 = self._attempt("D170 outer edge", far_edge_along_angle, mask, thigh_p3, width_angle)

        # D100: the leg opening, lifted off the frayed hem edge. Only D100 moves;
        # D150 still measures to the hem edge itself.
        d100_p1, d100_p2 = b1, b2
        if b1 is not None and settings["hem_lift_px"] > 0:
            lifted = self._attempt(
                "D100 hem lift", self._lift_hem_points, mask, b1, b2, leg_direction,
                c7 if c7 is not None else c4)
            if lifted is None:
                logger.warning("No leg direction for the D100 lift: measuring on the hem edge")
            else:
                d100_p1, d100_p2 = lifted

        # D180: the knee, a set walk down the inner leg from the crotch.
        knee_p1 = self._attempt(
            "D180 knee point", walk_outline, mask, c7, settings["knee_drop_px"], b2)
        knee_p2 = self._attempt("D180 outer edge", far_edge_along_angle, mask, knee_p1, width_angle)

        landmarks = {
            "t1": t1, "t2": t2, "t3": t3,
            "w1": w1, "w3": w3,
            "bl": bl, "bm": bm, "br": br,
            "m1": m1, "m2": m2, "m3": m3,
            "c1": c1, "c2": c2, "c3": c3, "c4": c4, "c5": c5, "c6": c6, "c7": c7,
            "b1": b1, "b2": b2,
            "d100_p1": d100_p1, "d100_p2": d100_p2,
            "thigh_p1": thigh_p1, "thigh_p2": thigh_p2,
            "thigh_p3": thigh_p3, "thigh_p4": thigh_p4,
            "knee_p1": knee_p1, "knee_p2": knee_p2,
        }
        candidates = {
            "D120": (w1, w3),
            "D100": (d100_p1, d100_p2),
            "D110": (c4, fly_top),
            "D130": (m1, m2, m3),
            "D140": (c1, c2, c3),
            "D090": (c4, c6),
            "D206": (bl, bm, br),
            "D160": (thigh_p1, thigh_p2),
            "D170": (thigh_p3, thigh_p4),
            "D180": (knee_p1, knee_p2),
            "D150": (c4, b2),
        }
        return self._finish(candidates, landmarks)

    # ------------------------------------------------------------------
    # Back view
    # ------------------------------------------------------------------

    def _back_keypoints(self, frame, mask):
        """Find the back rise, D190."""
        waist_p1, waist_p2 = self._attempt(
            "Waist corners", self._waist_points, mask, default=(None, None))
        c5, c4 = self._attempt(
            "Crotch detection", self._crotch_points, frame, waist_p1, waist_p2,
            default=(None, None))
        if c4 is None:
            c5 = None
            logger.warning("Crotch not detected: D190 is skipped")

        # Without the upper keypoint, go straight up from the crotch to the waist edge.
        waist_mid = None
        if c4 is not None and c5 is None:
            waist_mid = to_point(mask_analyzer.find_point_at_angle(mask, c4, -90))

        landmarks = {
            "waist_p1": waist_p1, "waist_p2": waist_p2, "waist_mid": waist_mid,
            "c4": c4, "c5": c5,
        }
        candidates = {"D190": (c4, c5 if c5 is not None else waist_mid)}
        return self._finish(candidates, landmarks)

    @staticmethod
    def _finish(candidates, landmarks):
        """Keep the codes whose points were all found, and tidy every point to ints."""
        keypoints = {
            code: [to_point(point) for point in points]
            for code, points in candidates.items()
            if all(point is not None for point in points)
        }
        landmarks = {name: to_point(point) for name, point in landmarks.items()}
        return keypoints, landmarks

    # ------------------------------------------------------------------
    # Landmarks from the detection engine
    # ------------------------------------------------------------------

    def _crotch_points(self, frame, waist_left, waist_right):
        """Return ``(upper, lower)``: the top and the bottom of the fly, in frame pixels.

        The crotch model looks at a crop hanging down from the waist, not at
        the whole frame, so the points it returns are moved back by the
        crop's origin.
        """
        roi, origin, _ = roi_cropper.trouser_waist_roi(frame, waist_left, waist_right)
        if roi is None or roi.size == 0:
            return None, None

        detections = self.detectors["crotch"].detect(
            enhance_contrast(roi), conf_threshold=self.conf_threshold)
        best = best_detection(detections)
        if best is None:
            return None, None

        if best.keypoints is not None and len(best.keypoints) > 1:
            upper, lower = best.keypoints[0], best.keypoints[1]
        else:
            # No keypoints: fall back to the top and bottom middle of the box.
            x1, y1, x2, y2 = best.box
            upper, lower = ((x1 + x2) / 2, y1), ((x1 + x2) / 2, y2)

        return (to_point((upper[0] + origin[0], upper[1] + origin[1])),
                to_point((lower[0] + origin[0], lower[1] + origin[1])))

    def _beltline_points(self, frame):
        """Return the waistband bottom at its left, middle and right, or three ``None``."""
        detector = self.detectors.get("beltline")
        if detector is None:
            return None, None, None

        mask = best_mask(detector.detect(frame, conf_threshold=self.conf_threshold), frame.shape)
        if mask is None:
            return None, None, None
        ys, xs = np.where(mask == 255)
        if len(xs) == 0:
            return None, None, None

        def bottom_at_column(target_x):
            column = np.where(xs == target_x)[0]
            if column.size == 0:
                target_x = int(xs[np.argmin(np.abs(xs - target_x))])
                column = np.where(xs == target_x)[0]
            return (int(target_x), int(ys[column].max()))

        return (bottom_at_column(int(xs.min())),
                bottom_at_column(int(round(xs.mean()))),
                bottom_at_column(int(xs.max())))

    # ------------------------------------------------------------------
    # Landmarks from the garment outline
    # ------------------------------------------------------------------

    def _waist_points(self, mask):
        """Return the two waist corners ``(left, right)`` on the top edge, or two ``None``."""
        corners = image_processor.detect_corner_points(mask)
        # Only the top fifth: long legs would pull the centre far below the waist.
        height = mask.shape[0]
        centre = mask_analyzer.find_centroid(mask[:max(1, int(height * 0.20)), :])
        if centre is None:
            centre = mask_analyzer.find_centroid(mask)
        if centre is None:
            return None, None

        top_middle = mask_analyzer.find_point_at_angle(mask, centre, -90)
        if top_middle is None:
            return None, None
        found = coordinate_analyzer.nearest_bisection_search(corners, top_middle)
        if not found:
            return None, None
        return to_point(found[0]), to_point(found[1])

    def _hem_points(self, mask):
        """Return ``(b1, b2, leg_direction)``: the hem corners of one leg.

        ``leg_direction`` is the length-1 direction the leg runs in, toward
        the hem, or ``None`` when the corners came from the fallback search.
        """
        ys, xs = np.where(mask == 255)
        if len(xs) == 0:
            return None, None, None

        # The rightmost outline pixel in the bottom tenth picks the leg.
        in_bottom = ys >= np.percentile(ys, 90)
        bottom_x, bottom_y = xs[in_bottom], ys[in_bottom]
        if len(bottom_x) == 0:
            return None, None, None
        rightmost = int(np.argmax(bottom_x))
        seed = (int(bottom_x[rightmost]), int(bottom_y[rightmost]))

        corners = image_processor.detect_corner_points(mask)
        hem, reason = self._hem_corners_from_leg_shape(mask, seed, corners)
        if hem is not None:
            return hem

        # Fallback: the nearest corners. Unreliable when the side seam bends
        # just above the hem, so say so.
        logger.warning("Hem corner search unavailable (%s): falling back to the nearest "
                       "corners, D100 may land on the side seam", reason)
        nearest = coordinate_analyzer.nearest_coordinates(corners, seed)
        if not nearest:
            return None, None, None
        point_a = nearest[0]
        nearest = coordinate_analyzer.nearest_coordinates(corners, point_a)
        if not nearest:
            return None, None, None
        return to_point(point_a), to_point(nearest[0]), None

    def _hem_corners_from_leg_shape(self, mask, seed, corners):
        """Find the two hem corners of the leg that holds ``seed`` from the leg's shape.

        The leg is cut out by its distance from the waist, not by a level band,
        so it is followed however the garment is turned. Its direction is a
        line fitted through the middles of slices across it. The hem corners
        are then the leg outline points furthest along the two
        "down-and-across" diagonals, which holds on tapered and flared legs
        alike.

        Returns:
            ``((b1, b2, leg_direction), None)`` on success, or
            ``(None, reason)`` when the leg shape could not be worked out.
        """
        ys, xs = np.where(mask == 255)
        points = np.column_stack((xs, ys)).astype(np.float64)

        # Waist reference: the middle of the garment's top fifth. The distance
        # from it grows down the leg whichever way the leg points.
        y_min, y_max = float(ys.min()), float(ys.max())
        top = points[points[:, 1] <= y_min + 0.2 * (y_max - y_min)]
        reference = top.mean(axis=0) if len(top) else points.mean(axis=0)
        distance = np.linalg.norm(points - reference, axis=1)
        farthest = float(distance.max())
        if farthest < 50:
            return None, "garment too small"

        # The outer part of that distance is the lower legs, each its own piece.
        lower = distance >= 0.70 * farthest
        region = np.zeros_like(mask, dtype=np.uint8)
        region[ys[lower], xs[lower]] = 255
        _, labels = cv2.connectedComponents(region)
        leg_label = labels[seed[1], seed[0]]
        if leg_label == 0:
            # On a folded garment the seed can sit outside that part; take the
            # lower leg nearest to it.
            region_y, region_x = np.where(region == 255)
            if len(region_x) == 0:
                return None, "no lower-leg region"
            nearest = np.argmin((region_x - seed[0]) ** 2 + (region_y - seed[1]) ** 2)
            leg_label = labels[region_y[nearest], region_x[nearest]]
        leg_ys, leg_xs = np.where(labels == leg_label)
        if len(leg_xs) < 50:
            return None, "lower-leg region too small"

        # Leg direction: a line through the middles of slices across the leg.
        # The slices stop short of the hem, whose own slices sit under one
        # corner when it is cut at a slant and would tip the direction over.
        leg_points = np.column_stack((leg_xs, leg_ys)).astype(np.float64)
        leg_distance = np.linalg.norm(leg_points - reference, axis=1)
        edges = np.linspace(0.70, 0.90, 6) * float(leg_distance.max())
        centres = [leg_points[(leg_distance >= low) & (leg_distance < high)].mean(axis=0)
                   for low, high in zip(edges[:-1], edges[1:])
                   if ((leg_distance >= low) & (leg_distance < high)).sum() >= 5]
        if len(centres) < 3:
            return None, "leg too short to take a direction from"
        centres = np.array(centres)
        _, _, vt = np.linalg.svd(centres - centres.mean(axis=0), full_matrices=False)
        along = vt[0]
        if np.dot(along, centres[-1] - centres[0]) < 0:
            along = -along                       # point toward the hem
        across = np.array([along[1], -along[0]])

        # The outline of the lower leg itself. Where it was cut off from the
        # rest sits furthest from the hem, so it can never win the extremes below.
        leg_mask = np.zeros_like(mask, dtype=np.uint8)
        leg_mask[leg_ys, leg_xs] = 255
        contours, _ = cv2.findContours(leg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None, "no leg contour"
        leg_outline = np.vstack(contours).reshape(-1, 2).astype(np.float64)
        if len(leg_outline) < 3:
            return None, "leg contour too short"

        b1 = leg_outline[np.argmax(leg_outline @ (along - across))]
        b2 = leg_outline[np.argmax(leg_outline @ (along + across))]

        # The hem runs across the leg, so b1 -> b2 must too. A pair that lines
        # up with the leg means one point has drifted up a seam.
        span_vector = b2 - b1
        span = float(np.linalg.norm(span_vector))
        if span < 20:
            return None, f"hem span {span:.0f}px too small"
        if abs(float(np.dot(span_vector / span, along))) > 0.8:
            return None, "hem points line up with the leg, not across it"

        b1 = self._snap_to_corner(b1, corners, 0.1 * span)
        b2 = self._snap_to_corner(b2, corners, 0.1 * span)
        return (b1, b2, along), None

    @staticmethod
    def _snap_to_corner(point, corners, max_distance):
        """Return the detected corner within ``max_distance`` of the point, else the point."""
        point = to_point(point)
        if not corners:
            return point
        corner_array = np.array(corners, dtype=np.float64)
        distances = np.linalg.norm(corner_array - np.array(point, dtype=np.float64), axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= max_distance:
            return to_point(corner_array[nearest])
        return point

    # ------------------------------------------------------------------
    # Points placed a pixel distance from a landmark
    # ------------------------------------------------------------------

    @staticmethod
    def _down_direction(top, crotch, leg_point=None):
        """Return the length-1 direction from the waist toward the crotch, or ``None``.

        When a hem point is known the direction is made to point toward it,
        so it can never come out upside down.
        """
        direction = unit_direction(top, crotch)
        if direction is None:
            return None
        if leg_point is not None:
            to_leg = np.array(leg_point, dtype=np.float64) - np.array(top, dtype=np.float64)
            if np.dot(direction, to_leg) < 0:
                direction = -direction
        return direction

    def _waist_width_points(self, mask, t1, t2, t3, crotch, leg_point):
        """Return the D120 ends: the waist corners moved down by ``waist_drop_px``."""
        if t1 is None or t3 is None:
            return None, None
        drop = self.settings["waist_drop_px"]
        if drop <= 0:
            return t1, t3

        down = self._down_direction(t2, crotch, leg_point)
        if down is None:
            logger.warning("No fly direction for the %g px D120 drop: D120 is skipped", drop)
            return None, None
        return (nearest_edge_point(mask, move_point(t1, down, drop)),
                nearest_edge_point(mask, move_point(t3, down, drop)))

    @staticmethod
    def _hip_v_points(mask, anchors, down, drop_px):
        """Return ``(left, tip, right)`` of a hip V, ``drop_px`` straight down from its anchors.

        The two sides land on the garment edge level with the dropped point,
        so they cannot slide along a sloping hip. The tip stays where it
        drops, inside the garment.
        """
        left_anchor, middle_anchor, right_anchor = anchors
        left = edge_point_at_level(
            mask, move_point(left_anchor, down, drop_px), down, away_from=middle_anchor)
        right = edge_point_at_level(
            mask, move_point(right_anchor, down, drop_px), down, away_from=middle_anchor)
        tip = clamp_point(move_point(middle_anchor, down, drop_px), mask)
        return left, tip, right

    def _thigh_points(self, mask, crotch, leg_point, waist_middle):
        """Return the inner-leg points for D160 and D170, a set drop below the crotch."""
        along = unit_direction(crotch, leg_point)
        if along is None:
            return None, None
        # Make sure the direction runs away from the waist.
        if waist_middle is not None:
            to_waist = (np.array(waist_middle, dtype=np.float64)
                        - np.array(crotch, dtype=np.float64))
            if np.dot(along, to_waist) > 0:
                along = -along

        settings = self.settings
        return (nearest_edge_point(mask, move_point(crotch, along, settings["thigh_drop_px"])),
                nearest_edge_point(mask, move_point(crotch, along, settings["mid_thigh_drop_px"])))

    def _lift_hem_points(self, mask, b1, b2, leg_direction, crotch):
        """Return the two hem corners moved ``hem_lift_px`` up the leg, back on the edge.

        The leg direction found with the hem is used when there is one; the
        crotch -> hem line stands in for it otherwise. Returns ``None`` when
        neither is known.
        """
        along = leg_direction
        if along is None:
            along = unit_direction(crotch, midpoint(b1, b2))
        if along is None:
            return None

        lift = self.settings["hem_lift_px"]
        lifted = [nearest_edge_point(mask, move_point(point, along, -lift)) for point in (b1, b2)]
        if any(point is None for point in lifted):
            return None
        return tuple(lifted)

    @staticmethod
    def _fallback_width_angle(mask, point, waist_left):
        """Pick left or right for the width walk when the hem direction is unknown."""
        if point is None:
            return 0
        if waist_left is not None:
            return -180 if point[0] >= waist_left[0] else 180
        centre = mask_analyzer.find_centroid(mask)
        if centre is None:
            return 0
        return 180 if point[0] >= centre[0] else 0
