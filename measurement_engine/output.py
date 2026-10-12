"""Showing and saving results.

These functions turn a ``MeasurementResult`` into something a person or
another program can use: a table on the screen, an annotated image file and a
JSON file. The program entry point uses them, and they can also be called on
their own.
"""

import json
import os

import cv2

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def collect_images(images):
    """Turn one path, a list of paths, or a folder into a list of image paths.

    Args:
        images: An image path, a list of image paths, or a folder. From a
            folder, every file with an image extension is taken, in name
            order. Sub-folders are not searched.

    Returns:
        A list of image paths.

    Raises:
        ValueError: No images were found.
    """
    if isinstance(images, (list, tuple)):
        paths = [str(path) for path in images]
    elif os.path.isdir(images):
        paths = sorted(
            os.path.join(images, name)
            for name in os.listdir(images)
            if name.lower().endswith(IMAGE_TYPES)
        )
    else:
        paths = [str(images)]

    if not paths:
        raise ValueError(f"No images found in: {images}")
    return paths


def print_results(image_path, result):
    """Print a table of the measurement codes found in one image.

    Args:
        image_path: The image the result belongs to; only its file name is shown.
        result: The ``MeasurementResult`` returned by ``detect_keypoints()``.
    """
    name = os.path.basename(image_path)

    if not result.keypoints:
        print(f"\n{name}  -  No keypoints found")
        return

    print(f"\n{name}  -  {result.garment} {result.view}, {len(result.keypoints)} codes")
    print(f"  {'code':<8}points (x, y)")
    for code, points in result.keypoints.items():
        print(f"  {code:<8}{'  '.join(str(tuple(point)) for point in points)}")


def save_results(image_path, result, output_dir):
    """Save one image's result as an annotated image and a JSON file.

    The files are named after the input image and the view:
    ``<image>_<view>_annotated.jpg`` and ``<image>_<view>_keypoints.json``.
    The image file is written only when the result has an annotated image.

    Args:
        image_path: The image the result belongs to; used for the file names.
        result: The ``MeasurementResult`` returned by ``detect_keypoints()``.
        output_dir: The folder to save into. It is created if it does not exist.

    Returns:
        ``(image_file, json_file)``. ``image_file`` is ``None`` when there was
        no annotated image to save.
    """
    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(str(image_path)))[0]
    base = os.path.join(output_dir, f"{stem}_{result.view}")

    image_file = None
    if result.annotated_image is not None:
        image_file = f"{base}_annotated.jpg"
        cv2.imwrite(image_file, result.annotated_image)

    json_file = f"{base}_keypoints.json"
    data = {
        "image": os.path.basename(str(image_path)),
        "garment": result.garment,
        "view": result.view,
        "count": len(result.keypoints),
        "keypoints": {code: [list(point) for point in points]
                      for code, points in result.keypoints.items()},
        "landmarks": {name: (list(point) if point is not None else None)
                      for name, point in result.landmarks.items()},
    }
    with open(json_file, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    return image_file, json_file
