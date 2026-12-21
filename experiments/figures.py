"""Generate reference-free examples and diagnostic plots for the Part B report."""

import matplotlib.pyplot as plt
import numpy as np

from algorithms import restoration
from algorithms.histogram import calculate_histogram
from algorithms.intensity import contrast_stretching, gamma_correction
from algorithms.utils import load_image, save_image
from .generate_pairs import OUTPUT, load_source, records


def real_examples():
    methods = {
        "noisy": lambda image: restoration.gaussian_filter(image, size=5),
        "low_contrast": contrast_stretching,
        "low_light": lambda image: gamma_correction(restoration.median_filter(image), gamma=0.6),
        "clock_motion": lambda image: restoration.laplacian_sharpen(image, amount=1),
    }
    for source, _ in records("real"):
        image = load_source(source)
        folder = OUTPUT / "real" / source.stem
        save_image(image, folder / "input.png")
        save_image(methods[source.stem](image), folder / "output.png")


def diagnostics():
    folder = OUTPUT / "examples" / "camera" / "gaussian"
    fig, axes = plt.subplots(3, 4, figsize=(11, 7.5), layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1, 0.55]})
    for column, (filename, title) in enumerate([
        ("input", "Gaussian noise"), ("gaussian_5", "Gaussian 5 × 5"),
        ("fft_10", "FFT radius 10"), ("fft_60", "FFT radius 60")
    ]):
        image = load_image(folder / f"{filename}.png")
        spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image))))
        axes[0, column].set_title(title, color="#143956", weight="bold")
        for row, values, limit in [(0, image, 255), (1, spectrum, 14)]:
            axes[row, column].imshow(values, cmap="gray", vmin=0, vmax=limit)
            axes[row, column].axis("off")
        ax = axes[2, column]
        ax.plot(calculate_histogram(image) / image.size, color="#087977", lw=1.2)
        ax.set(xlim=(0, 255), ylim=(0, 0.025), xticks=[0, 128, 255])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.savefig(OUTPUT / "diagnostics.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    real_examples()
    diagnostics()
