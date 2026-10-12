"""The parts every garment shares: input checks, views, closing, the result."""

import numpy as np
import pytest

from measurement_engine import GARMENTS, BaseGarment, MeasurementResult, Trousers
from measurement_engine.defaults import garment_defaults, run_defaults

from fakes import FakeDetector, blank_frame, trouser_frame


def test_registry_holds_garment_classes():
    assert GARMENTS["trousers"] is Trousers
    assert all(issubclass(garment, BaseGarment) for garment in GARMENTS.values())


def test_base_garment_cannot_be_used_directly():
    with pytest.raises(TypeError):
        BaseGarment({})


def test_missing_required_detector_is_refused():
    with pytest.raises(ValueError, match="needs a detector for: crotch"):
        Trousers(None)


def test_detector_without_detect_method_is_refused():
    with pytest.raises(TypeError, match="detect\\(\\) method"):
        Trousers("crotch.pt")


def test_from_detectors_builds_the_garment():
    crotch, beltline = FakeDetector(), FakeDetector()
    trousers = Trousers.from_detectors({"crotch": crotch, "beltline": beltline})
    assert trousers.detectors == {"crotch": crotch, "beltline": beltline}


def test_every_default_comes_from_defaults_json():
    defaults = garment_defaults("trousers")
    trousers = Trousers(FakeDetector())
    assert trousers.settings == defaults["settings"]
    assert trousers.annotation == defaults["annotation"]
    assert trousers.segment_thresh == defaults["segment_thresh"]
    assert trousers.conf_threshold == run_defaults()["conf_threshold"]


def test_named_values_replace_their_defaults():
    defaults = garment_defaults("trousers")
    trousers = Trousers(FakeDetector(), settings={"hip_drop_px": 400},
                        annotation={"max_width": 500}, segment_thresh=3.0, conf_threshold=0.8)
    assert trousers.settings == {**defaults["settings"], "hip_drop_px": 400}
    assert trousers.annotation == {**defaults["annotation"], "max_width": 500}
    assert trousers.segment_thresh == 3.0 and trousers.conf_threshold == 0.8


def test_annotation_width_setting_is_used():
    trousers = Trousers(FakeDetector(), annotation={"max_width": 300})
    assert trousers.detect_keypoints(trouser_frame()).annotated_image.shape[1] == 300


def test_unknown_setting_is_refused():
    with pytest.raises(ValueError, match="Unknown Trousers setting: hip_drop_mm"):
        Trousers(FakeDetector(), settings={"hip_drop_mm": 200})


def test_unknown_view_is_refused():
    with pytest.raises(ValueError, match="no view 'sleeve'"):
        Trousers(FakeDetector()).detect_keypoints(trouser_frame(), view="sleeve")


def test_view_defaults_to_the_first_one():
    result = Trousers(FakeDetector()).detect_keypoints(trouser_frame(), annotated_image=False)
    assert result.view == "front"


def test_missing_image_file_is_reported():
    with pytest.raises(FileNotFoundError, match="Image file not found"):
        Trousers(FakeDetector()).detect_keypoints("no_such_image.jpg")


def test_wrong_image_type_is_refused():
    with pytest.raises(TypeError, match="file path or a loaded image"):
        Trousers(FakeDetector()).detect_keypoints(123)


def test_image_can_be_given_as_a_file_path(tmp_path):
    import cv2

    path = tmp_path / "trousers.png"
    cv2.imwrite(str(path), trouser_frame())
    result = Trousers(FakeDetector()).detect_keypoints(str(path), annotated_image=False)
    assert "D120" in result.keypoints


def test_image_without_a_garment_gives_an_empty_result():
    result = Trousers(FakeDetector()).detect_keypoints(blank_frame())
    assert isinstance(result, MeasurementResult)
    assert result.keypoints == {}
    assert result.annotated_image is not None


def test_annotated_image_is_optional():
    frame = trouser_frame()
    trousers = Trousers(FakeDetector())
    assert trousers.detect_keypoints(frame, annotated_image=False).annotated_image is None
    assert isinstance(trousers.detect_keypoints(frame, annotated_image=True).annotated_image,
                      np.ndarray)


def test_close_releases_the_detectors_and_stops_further_use():
    crotch, beltline = FakeDetector(), FakeDetector()
    with Trousers(crotch, beltline) as trousers:
        pass
    assert crotch.closed and beltline.closed
    with pytest.raises(RuntimeError, match="has been closed"):
        trousers.detect_keypoints(trouser_frame())
