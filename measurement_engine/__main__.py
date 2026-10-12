"""Program entry point: run the engine from a settings file.

Usage, once the package is installed::

    measurement-engine my_config.json             # uses the named settings file
    python -m measurement_engine my_config.json   # the same thing

The program loads the settings, builds the garment (and the detection engine
objects it needs), runs it on every image in ``images`` and prints a table per
image. When ``save_results`` is on, it also saves an annotated image and a
JSON file per image into ``output_dir``. See ``config.py`` for the settings.

This module only joins the parts together.
"""

import argparse
import logging
import os

import cv2

from .builder import build_garment
from .config import load_config
from .output import collect_images, print_results, save_results


def main():
    """Run the engine once with the settings file given on the command line.

    A mistake in the settings (a missing file, an unknown garment or view, a
    model that does not fit its task) ends the run with a one-line error
    message. An image that cannot be read is reported and skipped, and the
    run continues with the next one. The models' memory is released when the
    run ends, whether it finished or was stopped by an error.
    """
    parser = argparse.ArgumentParser(
        prog="measurement-engine",
        description="Find garment measurement keypoints and draw them on each image.",
    )
    parser.add_argument("config", help="the JSON settings file")
    arguments = parser.parse_args()

    # Show the engine's warnings, e.g. "Crotch not detected: D110 ... are skipped".
    logging.basicConfig(level=logging.WARNING, format="  [%(levelname)s] %(message)s")

    try:
        config = load_config(arguments.config)
        image_paths = collect_images(config["images"])
        garment = build_garment(config)
    except (ValueError, TypeError, FileNotFoundError) as error:
        raise SystemExit(f"Error: {error}")

    print(f"Garment: {config['garment']} | View: {config['view']} "
          f"| Detectors: {', '.join(garment.detectors)} | Confidence >= {config['conf_threshold']}")

    images_done = 0
    codes_found = 0
    try:
        for image_path in image_paths:
            # Check the file first: with YOLO loaded, cv2.imread raises on a missing file.
            frame = cv2.imread(image_path) if os.path.isfile(image_path) else None
            if frame is None:
                print(f"\n{os.path.basename(image_path)}  -  Skipped: could not read this image")
                continue

            # Each image's frame and result are replaced on the next pass, so only
            # one image's data is held in memory at a time, however many images run.
            result = garment.detect_keypoints(
                frame, annotated_image=config["annotated_image"], view=config["view"])
            print_results(image_path, result)
            if config["save_results"]:
                save_results(image_path, result, config["output_dir"])

            images_done += 1
            codes_found += len(result.keypoints)
    finally:
        # Release the models even when the run is stopped by an error or Ctrl+C.
        garment.close()

    summary = f"\nDone: {images_done} images, {codes_found} codes found."
    if config["save_results"]:
        summary += f" Saved to: {config['output_dir']}"
    print(summary)


if __name__ == "__main__":
    main()
