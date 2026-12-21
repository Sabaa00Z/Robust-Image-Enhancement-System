"""Generate the fixed Part B image pairs offline from installed sample data."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
from skimage import data

from algorithms import degradation
from algorithms.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
PAIRS = DATA / "part_b_pairs"
OUTPUT = ROOT / "outputs" / "Part_B_Results"
SOURCES = {
    "repo": DATA,
    "skimage": Path(data.__file__).parent,
    "matplotlib": Path(matplotlib.get_data_path()) / "sample_data",
}


def records(split):
    with (DATA / "part_b.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["split"] == split:
                package, filename = row["source"].split("/", 1)
                yield SOURCES[package] / filename, int(row["seed"] or 0)


def load_source(path):
    # Decode the 77 MP panorama at reduced resolution before resizing.
    mode = cv2.IMREAD_REDUCED_GRAYSCALE_4 if path.name == "normal.jpg" else cv2.IMREAD_GRAYSCALE
    image = cv2.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(path)
    scale = min(1, 384 / max(image.shape))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def generate(split):
    for source, seed in records(split):
        clean = load_source(source)
        folder = PAIRS / split / source.stem
        images = {
            "clean": clean,
            "gaussian": degradation.gaussian_noise(clean, seed=seed),
            "impulse": degradation.salt_and_pepper(clean, seed=seed + 1),
            "blur": degradation.gaussian_blur(clean),
            "uneven": degradation.uneven_illumination(clean),
            "mixed": degradation.mixed_degradation(clean, seed=seed + 2),
        }
        for name, image in images.items():
            save_image(image, folder / f"{name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    generate(parser.parse_args().split)
