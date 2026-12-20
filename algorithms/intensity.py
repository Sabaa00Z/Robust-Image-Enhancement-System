
import numpy as np


def contrast_stretching(image):
    image = np.asarray(image, dtype=np.uint8)

    r_min = np.percentile(image, 5)
    r_max = np.percentile(image, 95)

    if r_max == r_min:
        return image.copy()

    result = (
        (image.astype(np.float32) - r_min)
        * 255.0 / (r_max - r_min)
    )

    return np.clip(result, 0, 255).astype(np.uint8)


def image_negative(image):
    return 255 - np.asarray(image, dtype=np.uint8)


def gamma_correction(image, gamma=0.5):
    if gamma <= 0:
        raise ValueError("Gamma must be greater than zero.")

    normalized = np.asarray(image, dtype=np.float32) / 255.0

    result = 255.0 * (normalized ** gamma)

    return np.clip(result, 0, 255).astype(np.uint8)


def log_transformation(image):
    image = np.asarray(image, dtype=np.uint8)
    image_float = image.astype(np.float32)

    max_value = np.max(image_float)

    if max_value == 0:
        return image.copy()

    c = 255.0 / np.log1p(max_value)
    result = c * np.log1p(image_float)

    return np.clip(result, 0, 255).astype(np.uint8)
