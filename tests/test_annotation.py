"""Drawing the keypoints, and saving results."""

import json

import cv2
import numpy as np

from measurement_engine import MeasurementResult
from measurement_engine.annotation import annotate
from measurement_engine.output import collect_images, save_results

from fakes import trouser_frame

OPTIONS = {"max_width": 450, "watermark": False, "label_text_size": 0.7,
           "fixed_tip_size": 10, "arrow_thickness": 3}
KEYPOINTS = {"D120": [(200, 100), (700, 100)], "D130": [(190, 300), (450, 340), (720, 300)]}


def test_annotate_returns_a_smaller_copy_and_leaves_the_frame_alone():
    frame = trouser_frame()
    before = frame.copy()
    image = annotate(frame, KEYPOINTS, OPTIONS)
    assert image.shape[1] == 450 and image.shape[0] == 700
    assert np.array_equal(frame, before)


def test_annotate_draws_on_the_image():
    frame = trouser_frame()
    plain = annotate(frame, {}, OPTIONS)
    drawn = annotate(frame, KEYPOINTS, OPTIONS)
    assert not np.array_equal(plain, drawn)


def test_annotate_needs_every_drawing_value():
    import pytest

    with pytest.raises(ValueError, match="Missing annotation setting: max_width"):
        annotate(trouser_frame(), KEYPOINTS, {k: v for k, v in OPTIONS.items() if k != "max_width"})


def test_annotate_skips_a_code_with_a_missing_point():
    frame = trouser_frame()
    plain = annotate(frame, {}, OPTIONS)
    drawn = annotate(frame, {"D120": [(200, 100), None]}, OPTIONS)
    assert np.array_equal(plain, drawn)


def test_watermark_logo_ships_with_the_package():
    frame = trouser_frame()
    plain = annotate(frame, {}, OPTIONS)
    marked = annotate(frame, {}, {**OPTIONS, "watermark": True})
    assert not np.array_equal(plain, marked)


def test_save_results_writes_the_image_and_the_json(tmp_path):
    result = MeasurementResult(
        garment="trousers", view="front", keypoints=KEYPOINTS,
        landmarks={"t1": (200, 100), "c4": None},
        annotated_image=annotate(trouser_frame(), KEYPOINTS, OPTIONS),
    )
    image_file, json_file = save_results("C:/photos/jeans.jpg", result, str(tmp_path))

    assert image_file.endswith("jeans_front_annotated.jpg")
    assert cv2.imread(image_file) is not None
    data = json.loads(open(json_file, encoding="utf-8").read())
    assert data["count"] == 2
    assert data["keypoints"]["D120"] == [[200, 100], [700, 100]]
    assert data["landmarks"] == {"t1": [200, 100], "c4": None}


def test_save_results_without_an_annotated_image_writes_only_the_json(tmp_path):
    result = MeasurementResult(garment="trousers", view="back")
    image_file, json_file = save_results("jeans.jpg", result, str(tmp_path))
    assert image_file is None
    assert json.loads(open(json_file, encoding="utf-8").read())["count"] == 0


def test_collect_images_takes_a_file_a_list_or_a_folder(tmp_path):
    for name in ("b.jpg", "a.png", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    assert collect_images("one.jpg") == ["one.jpg"]
    assert collect_images(["one.jpg", "two.jpg"]) == ["one.jpg", "two.jpg"]
    assert [p.replace("\\", "/").split("/")[-1] for p in collect_images(str(tmp_path))] == ["a.png", "b.jpg"]
