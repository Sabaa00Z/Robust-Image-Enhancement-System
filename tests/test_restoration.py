import unittest

import cv2
import numpy as np

from algorithms import degradation as deg
from algorithms import restoration as restore
from algorithms.metrics import calculate_mse
from algorithms.pipeline import FROZEN_ORDER, run_pipeline
from experiments.generate_pairs import records


class RestorationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(123).integers(0, 256, (39, 50), dtype=np.uint8)

    def test_degradation_seeds_and_input_preservation(self):
        original = self.image.copy()
        for model in (deg.gaussian_noise, deg.salt_and_pepper, deg.mixed_degradation):
            result = model(self.image, seed=5)
            np.testing.assert_array_equal(result, model(self.image, seed=5))
            self.assertFalse(np.array_equal(result, model(self.image, seed=6)))
            self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(self.image, original)

    def test_noise_extremes(self):
        np.testing.assert_array_equal(deg.gaussian_noise(self.image, 0), self.image)
        np.testing.assert_array_equal(deg.salt_and_pepper(self.image, 0), self.image)
        self.assertEqual(set(np.unique(deg.salt_and_pepper(self.image, 1))), {0, 255})
        clipped = deg.gaussian_noise(np.zeros_like(self.image), 5)
        self.assertLess(clipped.max(), 50)

    def test_light_gradient(self):
        white = np.full((2, 3), 200, dtype=np.uint8)
        np.testing.assert_array_equal(deg.uneven_illumination(white, 0.5)[0], [100, 150, 200])

    def test_true_convolution_and_signed_results(self):
        kernel = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
        expected = cv2.filter2D(self.image, cv2.CV_64F, cv2.flip(kernel.astype(float), -1),
                                borderType=cv2.BORDER_REFLECT_101)
        result = restore.convolve2d(self.image, kernel)
        self.assertLess(result.min(), 0)
        np.testing.assert_array_equal(result, expected)

    def test_mean_including_boundaries(self):
        for size in (1, 3, 5, 7):
            for image in (self.image, self.image[:2, :3], self.image[:1, :1]):
                expected = cv2.blur(image, (size, size), borderType=cv2.BORDER_REFLECT_101)
                np.testing.assert_array_equal(restore.mean_filter(image, size), expected)

    def test_impulse_vs_edge(self):
        clean = np.zeros_like(self.image)
        clean[:, 25:] = 255
        damaged = clean.copy()
        damaged[10, 10] = 255
        np.testing.assert_array_equal(restore.median_filter(damaged), clean)
        self.assertGreater(restore.mean_filter(damaged)[10, 24], 0)

    def test_blur_and_recovery(self):
        clean = np.zeros((81, 82), dtype=np.uint8)
        clean[15:65, 25:55] = 200
        blurred = deg.gaussian_blur(clean)
        for method in (restore.wiener_deblur, restore.laplacian_sharpen):
            result = method(blurred)
            self.assertLess(calculate_mse(clean, result), calculate_mse(clean, blurred))
            self.assertEqual(result.dtype, np.uint8)

    def test_flat_image_preserved(self):
        flat = np.full_like(self.image, 110)
        for method in (restore.mean_filter, restore.gaussian_filter, restore.median_filter,
                       restore.wiener_deblur, restore.laplacian_sharpen):
            np.testing.assert_array_equal(method(flat), flat)

    def test_invalid_parameters(self):
        for method, value in [(deg.salt_and_pepper, 1.1), (deg.gaussian_noise, -1),
                              (deg.uneven_illumination, -0.1), (deg.gaussian_blur, 0),
                              (restore.mean_filter, 0), (restore.gaussian_filter, 2),
                              (restore.median_filter, -1), (restore.laplacian_sharpen, -2)]:
            with self.assertRaises(ValueError):
                method(self.image, value)
        with self.assertRaises(ValueError):
            restore.wiener_deblur(self.image, balance=0)

    def test_split_and_frozen_order(self):
        paths = [path for split in ("dev", "test", "real") for path, _ in records(split)]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertTrue(all(path.is_file() for path in paths))
        self.assertGreaterEqual(len(paths), 30)
        self.assertEqual(len(list(records("test"))), 10)
        self.assertEqual(list(run_pipeline(self.image, FROZEN_ORDER)), ["gamma", "median", "gaussian"])
