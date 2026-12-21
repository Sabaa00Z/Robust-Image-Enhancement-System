"""Diagnostics shared by the interactive viewer and the team experiment."""

import cv2
import numpy as np

from .histogram import calculate_histogram


def low_contrast(image):
    return np.rint(128 + 0.4 * (image.astype(float) - 128)).astype(np.uint8)


def spectrum(image):
    magnitude = np.abs(np.fft.fftshift(np.fft.fft2(image))) / image.size
    # Fixed log scale in all panels. Unit pixel amplitude is the reference.
    db = 20 * np.log10(np.maximum(magnitude, 1e-4))
    return np.clip((db + 80) * 255 / 130, 0, 255).astype(np.uint8)


def histogram_plot(image):
    counts = calculate_histogram(image)
    heights = np.rint(155 * counts / counts.max()).astype(int)
    chart = np.full((190, 546, 3), 255, dtype=np.uint8)
    for i, height in enumerate(heights):
        chart[160-height:160, 16+2*i:18+2*i] = (10, 115, 108)
    for value in (0, 64, 128, 192, 255):
        cv2.putText(chart, str(value), (5 + 2*value, 181), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (20, 50, 70), 1, cv2.LINE_AA)
    return chart


def neighborhood(image, row, col):
    """Report actual neighbors only. Do not invent pixels outside the frame."""
    if not (0 <= row < image.shape[0] and 0 <= col < image.shape[1]):
        raise ValueError("Choose a pixel inside the image.")
    four, eight = [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            y, x = row + dy, col + dx
            if (dx or dy) and 0 <= y < image.shape[0] and 0 <= x < image.shape[1]:
                entry = [y, x, int(image[y, x])]
                eight.append(entry)
                if abs(dx) + abs(dy) == 1:
                    four.append(entry)
    return {"center": [row, col, int(image[row, col])], "N4": four, "N8": eight}
