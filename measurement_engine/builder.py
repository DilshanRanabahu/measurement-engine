"""Building the working objects from a loaded settings file.

``build_garment()`` turns the dictionary ``config.load_config()`` returns into
a ready garment object: it creates the detection engine objects named in
``detectors`` and hands them to the garment class named by ``garment``.

This is the one place in the package that creates detection engine objects.
The garment classes only receive them.
"""

from .garments import GARMENTS


def build_detectors(detector_settings, device):
    """Create one detection engine object per entry of the ``detectors`` setting.

    Args:
        detector_settings: Name -> detector settings, as ``load_config`` returns them.
        device: ``"auto"``, ``"cpu"`` or ``"cuda"``, used for every detector.

    Returns:
        Name -> detection engine object.

    Raises:
        ValueError: A task is unknown, or the detection engine refuses the settings.
        FileNotFoundError: A weights file does not exist.
    """
    from detection_engine import ObjectDetection, ObjectSegmentation, PoseDetection

    tasks = {
        "detect": ObjectDetection,
        "segment": ObjectSegmentation,
        "pose": PoseDetection,
    }

    detectors = {}
    try:
        for name, entry in detector_settings.items():
            task_class = tasks.get(entry["task"])
            if task_class is None:
                raise ValueError(
                    f"Unknown task '{entry['task']}' for the '{name}' detector. "
                    f"Use one of: {', '.join(tasks)}."
                )
            detectors[name] = task_class(
                entry["weights_path"],
                lib=entry["lib"],
                model_name=entry["model_name"],
                device=device,
                **entry["model_kwargs"],
            )
    except Exception:
        # Do not leave the models that did load holding memory.
        for detector in detectors.values():
            detector.close()
        raise
    return detectors


def build_garment(config):
    """Create the garment object a settings file describes, with its models loaded.

    Args:
        config: The dictionary returned by ``config.load_config()``.

    Returns:
        The garment object, e.g. a ``Trousers``. Close it when you have
        finished (or use it in a ``with`` block) to release the models.

    Raises:
        ValueError: A task is unknown, or the detection engine refuses the settings.
        FileNotFoundError: A weights file does not exist.
    """
    detectors = build_detectors(config["detectors"], config["device"])
    return GARMENTS[config["garment"]].from_detectors(
        detectors,
        settings=config["settings"],
        annotation=config["annotation"],
        segment_thresh=config["segment_thresh"],
        conf_threshold=config["conf_threshold"],
    )
