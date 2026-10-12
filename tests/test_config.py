"""Loading and checking the JSON settings file."""

import json

import pytest

from measurement_engine.config import load_config
from measurement_engine.defaults import garment_defaults, run_defaults

GOOD = {
    "garment": "trousers",
    "view": "front",
    "images": "C:/images",
    "detectors": {
        "crotch": {"task": "pose", "weights_path": "C:/models/crotch.pt"},
        "beltline": {"task": "segment", "lib": "rfdetr", "model_name": "RFDETRSegNano",
                     "weights_path": "C:/models/beltline.pth"},
    },
}


def write(tmp_path, settings):
    path = tmp_path / "config.json"
    path.write_text(settings if isinstance(settings, str) else json.dumps(settings), encoding="utf-8")
    return str(path)


def changed(**changes):
    settings = json.loads(json.dumps(GOOD))
    settings.update(changes)
    return settings


def test_good_file_loads_with_defaults_filled_in(tmp_path):
    config = load_config(write(tmp_path, GOOD))
    run, garment = run_defaults(), garment_defaults("trousers")
    for name, value in run.items():
        assert config[name] == value
    assert config["settings"] == garment["settings"]
    assert config["annotation"] == garment["annotation"]
    assert config["segment_thresh"] == garment["segment_thresh"]
    assert config["detectors"]["crotch"] == {
        "task": "pose", "weights_path": "C:/models/crotch.pt",
        "lib": "yolo", "model_name": None, "model_kwargs": {},
    }
    assert config["detectors"]["beltline"]["lib"] == "rfdetr"


def test_settings_file_changes_only_the_values_it_names(tmp_path):
    settings = changed(settings={"hip_drop_px": 500}, annotation={"max_width": 1024},
                       segment_thresh=3.0, conf_threshold=0.7)
    config = load_config(write(tmp_path, settings))
    garment = garment_defaults("trousers")
    assert config["settings"] == {**garment["settings"], "hip_drop_px": 500}
    assert config["annotation"] == {**garment["annotation"], "max_width": 1024}
    assert config["segment_thresh"] == 3.0 and config["conf_threshold"] == 0.7


def test_a_settings_file_must_be_named():
    with pytest.raises(ValueError, match="No settings file was given"):
        load_config(None)


def test_defaults_json_has_what_every_garment_needs():
    from measurement_engine import GARMENTS
    from measurement_engine.annotation import OPTION_NAMES

    assert set(run_defaults()) == {"conf_threshold", "device", "annotated_image",
                                   "save_results", "output_dir"}
    for name in GARMENTS:
        garment = garment_defaults(name)
        assert set(garment) == {"segment_thresh", "settings", "annotation"}
        assert set(garment["annotation"]) == set(OPTION_NAMES)


def test_example_settings_files_are_valid():
    import os

    examples = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
    for name in ("trousers_front.json", "trousers_back.json"):
        assert load_config(os.path.join(examples, name))["garment"] == "trousers"


def test_optional_detector_may_be_left_out(tmp_path):
    settings = changed(detectors={"crotch": GOOD["detectors"]["crotch"]}, view="back")
    assert list(load_config(write(tmp_path, settings))["detectors"]) == ["crotch"]


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config(str(tmp_path / "nothing.json"))


def test_bad_json_names_the_line(tmp_path):
    with pytest.raises(ValueError, match=r"not valid JSON \(line 2\)"):
        load_config(write(tmp_path, '{\n  "garment": "trousers",,\n}'))


@pytest.mark.parametrize("settings, message", [
    (changed(colour="blue"), "Unknown setting in .*: colour"),
    ({k: v for k, v in GOOD.items() if k != "view"}, "Missing setting in .*: view"),
    (changed(garment="hat"), "Unknown garment 'hat'.* Use one of: trousers"),
    (changed(view="sleeve"), "Unknown view 'sleeve' for trousers.* front, back"),
    (changed(detectors={"beltline": GOOD["detectors"]["beltline"]}), "Missing detector in .*: crotch"),
    (changed(detectors={**GOOD["detectors"], "collar": {}}), "Unknown detector in .*: collar"),
    (changed(detectors={"crotch": {"task": "pose"}}),
     'Missing setting in the "crotch" detector in .*: weights_path'),
    (changed(detectors={"crotch": {"task": "pose", "weights_path": "a.pt", "weights": "b.pt"}}),
     'Unknown setting in the "crotch" detector in .*: weights'),
    (changed(settings={"hip_drop_mm": 200}), 'Unknown name in "settings" in .*: hip_drop_mm'),
    (changed(annotation={"colour": "red"}), 'Unknown name in "annotation" in .*: colour'),
])
def test_mistakes_give_a_clear_error(tmp_path, settings, message):
    with pytest.raises(ValueError, match=message):
        load_config(write(tmp_path, settings))
