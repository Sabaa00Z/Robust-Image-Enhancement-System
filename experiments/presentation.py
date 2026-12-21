"""Render side-by-side experimental results for the practical defense."""
import matplotlib.pyplot as plt
from .generate_pairs import OUTPUT
from algorithms.utils import load_image

panels = {
    "mixed": ("examples/astronaut/mixed", ["clean", "input", "gamma-median-gaussian/3_gaussian"]),
    "contrast": ("enhancement/contrast", ["input", "stretch", "gamma_0.6"]),
    "impulses": ("examples/camera/impulse", ["input", "mean_3", "median_3"]),
    "frequency": ("enhancement", ["low_10", "low_60", "high_60"]),
    "text": ("examples/page/mixed", ["clean", "input", "gamma-median-gaussian/3_gaussian"]),
}

if __name__ == "__main__":
    for name, (folder, files) in panels.items():
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, file in zip(axes, files):
            ax.imshow(load_image(OUTPUT / folder / (file + ".png")), cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
        fig.subplots_adjust(0, 0, 1, 1, wspace=0.03)
        fig.savefig(OUTPUT / f"panel_{name}.png", dpi=120, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
