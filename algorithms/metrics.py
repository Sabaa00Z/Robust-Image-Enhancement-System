
import numpy as np
from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)


def calculate_mse(reference, processed):
    return mean_squared_error(reference, processed)


def calculate_psnr(reference, processed):
    return peak_signal_noise_ratio(
        reference,
        processed,
        data_range=255
    )


def calculate_ssim(reference, processed):
    return structural_similarity(
        reference,
        processed,
        data_range=255
    )


def evaluate_image(reference, processed):
    return {
        "MSE": calculate_mse(reference, processed),
        "PSNR": calculate_psnr(reference, processed),
        "SSIM": calculate_ssim(reference, processed)
    }
