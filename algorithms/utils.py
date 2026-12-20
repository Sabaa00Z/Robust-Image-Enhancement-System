
import cv2
import numpy as np
from pathlib import Path


def load_image(image_path, grayscale=True):
    image_path = str(image_path)

    if grayscale:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    else:
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)

        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {image_path}"
        )

    return image


def convert_to_grayscale(image):
    if image.ndim == 2:
        return image.copy()

    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def save_image(image, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    image = np.asarray(image, dtype=np.uint8)

    success = cv2.imwrite(str(output_path), image)

    if not success:
        raise IOError(f"Could not save image: {output_path}")

    return str(output_path)
