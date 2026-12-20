
import numpy as np
import cv2


def low_pass_filter(image, radius=30):
    """Keep low-frequency components and remove high frequencies."""

    if radius <= 0:
        raise ValueError("Radius must be greater than zero.")

    image = np.asarray(image, dtype=np.uint8)

    rows, cols = image.shape
    crow, ccol = rows // 2, cols // 2

    dft = np.fft.fft2(image)
    dft_shift = np.fft.fftshift(dft)

    y, x = np.ogrid[:rows, :cols]
    distance = np.sqrt((x - ccol)**2 + (y - crow)**2)

    mask = (distance <= radius).astype(np.float32)

    filtered = dft_shift * mask

    result = np.fft.ifft2(np.fft.ifftshift(filtered))
    result = np.abs(result)

    return np.clip(result, 0, 255).astype(np.uint8)


def high_pass_filter(image, radius=30):
    """Keep high-frequency components and remove low frequencies."""

    if radius <= 0:
        raise ValueError("Radius must be greater than zero.")

    image = np.asarray(image, dtype=np.uint8)

    rows, cols = image.shape
    crow, ccol = rows // 2, cols // 2

    dft = np.fft.fft2(image)
    dft_shift = np.fft.fftshift(dft)

    y, x = np.ogrid[:rows, :cols]
    distance = np.sqrt((x - ccol)**2 + (y - crow)**2)

    mask = (distance > radius).astype(np.float32)

    filtered = dft_shift * mask

    result = np.fft.ifft2(np.fft.ifftshift(filtered))
    result = np.abs(result)

    return np.clip(result, 0, 255).astype(np.uint8)


def high_boost_filter(image, A=1.5, kernel_size=5):
    """Enhance image details using Gaussian high-boost filtering."""

    if A < 1:
        raise ValueError("A must be greater than or equal to 1.")

    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number.")

    image = np.asarray(image, dtype=np.uint8)

    blurred = cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0
    )

    original = image.astype(np.float32)
    blurred = blurred.astype(np.float32)

    # Correct High Boost formula
    mask = original - blurred
    result = original + (A - 1) * mask

    return np.clip(result, 0, 255).astype(np.uint8)
