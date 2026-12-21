"""Controlled degradation of 8-bit grayscale images. Seeds are local to each run."""

import cv2
import numpy as np


def to_uint8(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def gaussian_noise(image, sigma=20, seed=42):
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Noise standard deviation must be nonnegative.")
    noise = np.random.default_rng(seed).normal(0, sigma, image.shape)
    return to_uint8(image + noise)


def salt_and_pepper(image, amount=0.05, seed=42):
    """Each pixel becomes black or white with probability amount/2 each."""
    if not 0 <= amount <= 1:
        raise ValueError("Noise probability must be in [0, 1].")
    draw = np.random.default_rng(seed).random(image.shape)
    result = image.copy()
    result[draw < amount / 2] = 0
    result[draw >= 1 - amount / 2] = 255
    return result


def uneven_illumination(image, strength=0.6):
    if not 0 <= strength <= 1:
        raise ValueError("Shading strength must be in [0, 1].")
    gain = np.linspace(1 - strength, 1, image.shape[1])
    return to_uint8(image * gain)


def blur_kernel(sigma):
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Blur sigma must be positive.")
    radius = int(np.ceil(3 * sigma))
    return cv2.getGaussianKernel(2 * radius + 1, sigma)


def gaussian_blur(image, sigma=1.5):
    kernel = blur_kernel(sigma)
    blurred = cv2.sepFilter2D(image, cv2.CV_64F, kernel, kernel,
                              borderType=cv2.BORDER_REFLECT_101)
    return to_uint8(blurred)


def mixed_degradation(image, seed=42):
    """Fixed low-light experiment with both continuous and impulse noise."""
    shaded = uneven_illumination(image, 0.6)
    noisy = gaussian_noise(shaded, sigma=12, seed=seed)
    return salt_and_pepper(noisy, amount=0.04, seed=seed + 1)
