"""Small example: use the measurement engine from your own code.

Every setting (models, images, pixel distances, output folder) is read from a
JSON settings file; nothing is configured in this script. It does the same
work as the command ``measurement-engine trousers_front.json``.

Run it with the settings file to use:

    python trousers_example.py trousers_front.json
"""

import sys

from measurement_engine import build_garment, load_config
from measurement_engine.output import collect_images, print_results, save_results

config = load_config(sys.argv[1] if len(sys.argv) > 1 else None)

# build_garment loads the models with the detection engine and hands them to
# the garment class. The `with` block releases their memory when the work is done.
with build_garment(config) as garment:
    for image in collect_images(config["images"]):
        result = garment.detect_keypoints(
            image, annotated_image=config["annotated_image"], view=config["view"])

        print_results(image, result)
        if config["save_results"]:
            image_file, json_file = save_results(image, result, config["output_dir"])
            print("Saved:", image_file)
