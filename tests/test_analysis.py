import unittest

import cv2
import numpy as np

from algorithms.analysis import low_contrast, neighborhood, spectrum
from algorithms.histogram import histogram_equalization
from gui.analysis_gui import inspect_image


class AnalysisTests(unittest.TestCase):
    def test_adjacency(self):
        a = np.arange(9).reshape(3, 3)
        center = neighborhood(a, 1, 1)
        self.assertEqual([v[2] for v in center["N4"]], [1, 3, 5, 7])
        self.assertEqual(len(center["N8"]), 8)
        self.assertEqual(len(neighborhood(a, 0, 0)["N8"]), 3)
        with self.assertRaises(ValueError):
            neighborhood(a, -1, 0)

    def test_spectrum_dc_and_passbands(self):
        image = np.full((9, 12), 100, dtype=np.uint8)
        self.assertEqual(np.unravel_index(spectrum(image).argmax(), image.shape), (4, 6))
        info, gray, chart, fft, low, high, neighbors = inspect_image(image, 3, 0, 0)
        self.assertIn("100–100", info)
        np.testing.assert_array_equal(low, image)
        self.assertFalse(high.any())
        self.assertEqual(neighbors["center"], [0, 0, 100])

    def test_enhancement(self):
        ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
        reduced = low_contrast(ramp)
        self.assertLess(np.ptp(reduced), np.ptp(ramp))
        for a in (reduced, ramp, np.full_like(ramp, 37)):
            delta = cv2.absdiff(histogram_equalization(a), cv2.equalizeHist(a))
            self.assertLessEqual(delta.max(), 1)
