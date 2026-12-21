"""Fixed settings for the controlled mixed-noise processing-order comparison."""

from .intensity import gamma_correction
from .restoration import gaussian_filter, median_filter

ORDERS = ("median-gaussian-gamma", "gaussian-median-gamma", "gamma-median-gaussian")
# Selected by maximum mean SSIM on the 16 development sources.
FROZEN_ORDER = "gamma-median-gaussian"


def run_pipeline(image, order):
    if order not in ORDERS:
        raise ValueError("Unknown processing order.")
    operations = {
        "median": lambda x: median_filter(x, 3),
        "gaussian": lambda x: gaussian_filter(x, 3, 0.8),
        "gamma": lambda x: gamma_correction(x, 0.75),
    }
    stages = {}
    for step in order.split("-"):
        image = operations[step](image)
        stages[step] = image
    return stages
