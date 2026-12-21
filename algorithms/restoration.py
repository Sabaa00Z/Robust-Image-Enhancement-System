"""Spatial filters and regularized restoration for grayscale images."""

import cv2
import numpy as np

from .degradation import blur_kernel, to_uint8


def _check_size(size):
    if not isinstance(size, (int, np.integer)) or size < 1 or size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd integer.")


def convolve2d(image, kernel):
    """True NumPy convolution. Return signed floats before rounding or clipping."""
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    if image.ndim != 2 or not image.size or kernel.ndim != 2:
        raise ValueError("Expected a nonempty grayscale image and a 2D kernel.")
    kh, kw = kernel.shape
    _check_size(kh)
    _check_size(kw)
    # Mirror without duplicating the edge pixel, like OpenCV BORDER_REFLECT_101.
    padded = np.pad(image, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="reflect")
    h, w = image.shape
    result = np.zeros_like(image)
    # Accumulate one shifted image per coefficient, avoiding an H x W x kh x kw array.
    for (row, col), weight in np.ndenumerate(kernel[::-1, ::-1]):
        result += weight * padded[row:row + h, col:col + w]
    return result


def mean_filter(image, size=3):
    _check_size(size)
    kernel = np.full((size, size), 1.0 / (size * size))
    return to_uint8(convolve2d(image, kernel))


def median_filter(image, size=3):
    _check_size(size)
    # medianBlur normally replicates edges. Supply our own reflected border.
    r = size // 2
    if r == 0:
        return image.copy()
    padded = np.pad(image, r, mode="reflect")
    return cv2.medianBlur(padded, size)[r:-r, r:-r].copy()


def gaussian_filter(image, size=3, sigma=1.0):
    _check_size(size)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Gaussian sigma must be positive.")
    return cv2.GaussianBlur(image, (size, size), sigma, borderType=cv2.BORDER_REFLECT_101)


def laplacian_sharpen(image, amount=0.5):
    if not np.isfinite(amount) or amount < 0:
        raise ValueError("Sharpening strength must be nonnegative.")
    laplacian = convolve2d(image, [[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    return to_uint8(image - amount * laplacian)


def wiener_deblur(image, sigma=1.5, balance=0.003):
    """Approximate Wiener inverse for the Gaussian blur model, with unit DC gain."""
    if not np.isfinite(balance) or balance <= 0:
        raise ValueError("Regularization must be positive.")
    kernel = blur_kernel(sigma)
    # Mirror beyond the blur radius to reduce wraparound artifacts at the seam.
    pad = 2 * len(kernel)
    padded = np.pad(image, pad, mode="reflect")
    psf = np.zeros_like(padded, dtype=float)
    psf[:len(kernel), :len(kernel)] = kernel @ kernel.T
    radius = len(kernel) // 2
    transfer = np.fft.rfft2(np.roll(psf, (-radius, -radius), axis=(0, 1)))
    inverse = (1 + balance) * transfer.conj() / (np.abs(transfer)**2 + balance)
    restored = np.fft.irfft2(np.fft.rfft2(padded) * inverse, s=padded.shape)
    return to_uint8(restored[pad:-pad, pad:-pad])
