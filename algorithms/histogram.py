
import numpy as np


def calculate_histogram(image):
    image = np.asarray(image, dtype=np.uint8)
    return np.bincount(image.ravel(), minlength=256)


def histogram_equalization(image):
    image = np.asarray(image, dtype=np.uint8)

    histogram = calculate_histogram(image)

    cdf = histogram.cumsum()

    nonzero_cdf = cdf[cdf > 0]

    if len(nonzero_cdf) == 0:
        return image.copy()

    cdf_min = nonzero_cdf[0]
    total_pixels = image.size

    if total_pixels == cdf_min:
        return image.copy()

    lookup_table = (
        (cdf - cdf_min) * 255 / (total_pixels - cdf_min)
    )

    lookup_table = np.clip(
        lookup_table, 0, 255
    ).astype(np.uint8)

    return lookup_table[image]


def plot_histogram(image, title="Image Histogram"):
    import matplotlib.pyplot as plt

    histogram = calculate_histogram(image)

    plt.figure(figsize=(8, 4))
    plt.plot(histogram)
    plt.title(title)
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")
    plt.xlim(0, 255)
    plt.grid()
    plt.show()
