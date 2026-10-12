"""Trouser keypoints, on a drawn pair of trousers with fake detectors."""

import cv2
import numpy as np
import pytest

from measurement_engine import Trousers

from fakes import (
    FLY_BOTTOM,
    FLY_TOP,
    TROUSER_OUTLINE,
    FakeCrotchDetector,
    FakeDetector,
    beltline_detector,
    trouser_frame,
)

FRONT_CODES = {"D120", "D100", "D110", "D130", "D140", "D090", "D206",
               "D160", "D170", "D180", "D150"}

# Distances that fit the drawn trousers (the defaults are for a 1638 x 3343 image).
SETTINGS = {
    "high_hip_drop_px": 120, "hip_drop_px": 240, "thigh_drop_px": 40,
    "mid_thigh_drop_px": 250, "knee_drop_px": 400, "hem_lift_px": 10,
}

# The crop the crotch model is given starts at the left waist corner, a tenth
# of its height above the waist (see tools.roi_cropper.trouser_waist_roi).
CROP_ORIGIN = (200, 30)


def distance_to_outline(point):
    return abs(cv2.pointPolygonTest(TROUSER_OUTLINE, (float(point[0]), float(point[1])), True))


def near(point, expected, tolerance=6):
    return np.hypot(point[0] - expected[0], point[1] - expected[1]) <= tolerance


@pytest.fixture
def front():
    crotch = FakeCrotchDetector(CROP_ORIGIN)
    trousers = Trousers(crotch, beltline_detector(), settings=SETTINGS)
    return trousers.detect_keypoints(trouser_frame(), annotated_image=False, view="front"), crotch


def test_front_finds_every_code(front):
    result, _ = front
    assert set(result.keypoints) == FRONT_CODES
    assert result.garment == "trousers" and result.view == "front"


def test_crotch_model_sees_a_crop_and_points_come_back_in_frame_pixels(front):
    result, crotch = front
    crop = crotch.images[0]
    assert crop.shape[0] < 1400 and crop.shape[1] < 900
    assert near(result.landmarks["c5"], FLY_TOP)
    assert near(result.landmarks["c4"], FLY_BOTTOM)
    assert result.keypoints["D110"] == [result.landmarks["c4"], result.landmarks["c5"]]


def test_waist_corners_are_the_top_corners(front):
    result, _ = front
    left, right = result.keypoints["D120"]
    assert near(left, (200, 100)) and near(right, (700, 100))


def test_leg_opening_and_inseam_end_on_the_right_leg_hem(front):
    result, _ = front
    assert near(result.landmarks["b1"], (760, 1300))
    assert near(result.landmarks["b2"], (520, 1300))
    # D150 runs from the fly bottom to the inner hem corner itself.
    assert result.keypoints["D150"] == [result.landmarks["c4"], result.landmarks["b2"]]
    # D100 is lifted off the hem edge, so it sits above the corners.
    for lifted, corner in zip(result.keypoints["D100"], (result.landmarks["b1"], result.landmarks["b2"])):
        assert corner[1] - lifted[1] == pytest.approx(SETTINGS["hem_lift_px"], abs=4)


def test_hip_lines_drop_by_the_pixel_settings(front):
    result, _ = front
    belt_bottom = result.landmarks["bm"][1]
    assert result.keypoints["D130"][1][1] - belt_bottom == pytest.approx(SETTINGS["high_hip_drop_px"], abs=3)
    assert result.keypoints["D140"][1][1] - belt_bottom == pytest.approx(SETTINGS["hip_drop_px"], abs=3)
    # A V has three points: left edge, tip, right edge.
    assert all(len(result.keypoints[code]) == 3 for code in ("D130", "D140", "D206"))


def test_line_ends_sit_on_the_garment_edge(front):
    result, _ = front
    on_edge = {
        "D120": (0, 1), "D100": (0, 1), "D130": (0, 2), "D140": (0, 2), "D090": (1,),
        "D160": (0, 1), "D170": (0, 1), "D180": (0, 1), "D150": (1,),
    }
    for code, indexes in on_edge.items():
        for index in indexes:
            assert distance_to_outline(result.keypoints[code][index]) <= 4, (code, index)


def test_thigh_and_knee_lines_run_down_the_leg_in_order(front):
    result, _ = front
    heights = [result.keypoints[code][0][1] for code in ("D160", "D170", "D180")]
    assert FLY_BOTTOM[1] < heights[0] < heights[1] < heights[2] < 1300


def test_missing_crotch_detection_only_costs_the_codes_that_need_it():
    trousers = Trousers(FakeDetector([]), beltline_detector(), settings=SETTINGS)
    result = trousers.detect_keypoints(trouser_frame(), annotated_image=False, view="front")
    assert {"D120", "D100", "D206"} <= set(result.keypoints)
    assert not {"D110", "D090", "D150", "D160", "D170", "D180"} & set(result.keypoints)
    assert result.landmarks["c4"] is None


def test_without_a_beltline_detector_the_hips_drop_from_the_waist_top():
    trousers = Trousers(FakeCrotchDetector(CROP_ORIGIN), settings=SETTINGS)
    result = trousers.detect_keypoints(trouser_frame(), annotated_image=False, view="front")
    assert "D206" not in result.keypoints
    assert {"D130", "D140"} <= set(result.keypoints)
    fly_top = result.landmarks["c5"][1]
    assert result.keypoints["D130"][1][1] - fly_top == pytest.approx(SETTINGS["high_hip_drop_px"], abs=3)


def test_crotch_box_is_used_when_the_model_gives_no_keypoints():
    trousers = Trousers(FakeCrotchDetector(CROP_ORIGIN, with_keypoints=False), settings=SETTINGS)
    result = trousers.detect_keypoints(trouser_frame(), annotated_image=False, view="front")
    assert near(result.landmarks["c5"], FLY_TOP)
    assert near(result.landmarks["c4"], FLY_BOTTOM)


def test_waist_drop_moves_the_waist_line_down():
    settings = {**SETTINGS, "waist_drop_px": 30}
    trousers = Trousers(FakeCrotchDetector(CROP_ORIGIN), settings=settings)
    result = trousers.detect_keypoints(trouser_frame(), annotated_image=False, view="front")
    assert all(point[1] == pytest.approx(130, abs=4) for point in result.keypoints["D120"])


def test_back_finds_the_rise():
    crotch = FakeCrotchDetector(CROP_ORIGIN)
    beltline = FakeDetector()
    trousers = Trousers(crotch, beltline)
    result = trousers.detect_keypoints(trouser_frame(), annotated_image=False, view="back")
    assert set(result.keypoints) == {"D190"}
    lower, upper = result.keypoints["D190"]
    assert near(lower, FLY_BOTTOM) and near(upper, FLY_TOP)
    assert beltline.images == []          # the back view does not use the beltline model
