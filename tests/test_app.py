import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio as gr
from app import demo
from gui.part_a_gui import process_image
from gui import part_b_gui as gui


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(patch.object(gui, "RUNS", Path(directory.name)))
        self.image = np.random.default_rng(3).integers(0, 256, (24, 31, 3), dtype=np.uint8)

    def apply(self, problem, method, reference=None):
        return gui.process_restoration(self.image, reference, problem, method, 3, 1.0,
                                       0.5, 20, 0.05, 1.5, 0.6, 42, 0.003, 0.75)

    def test_combined_app_and_part_a(self):
        names = {entry["api_name"] for entry in demo.config["dependencies"]}
        self.assertTrue({"process_image", "process_restoration"} <= names)
        for name in ("Contrast Stretching", "Negative", "Gamma Correction", "Log Transformation",
                     "Histogram Equalization", "Low Pass Filter", "High Pass Filter", "High Boost Filter"):
            result = process_image(self.image, name, 1)
            self.assertEqual(result.shape, self.image.shape[:2])
        np.testing.assert_array_equal(result, self.image.mean(axis=2).astype(np.uint8))

    def test_all_restoration_combinations(self):
        for problem in gui.PROBLEMS:
            for method in gui.METHODS:
                with self.subTest(problem=problem, method=method):
                    before, result, report, path = self.apply(problem, method)
                    self.assertEqual(result.shape, before.shape)
                    with ZipFile(path) as archive:
                        self.assertEqual("metrics.csv" in archive.namelist(), problem != gui.REAL)
                        self.assertEqual("PSNR" in report, problem != gui.REAL)
                        saved = cv2.imdecode(np.frombuffer(archive.read("restored.png"), np.uint8), 0)
                        np.testing.assert_array_equal(saved, result)
                        if method == gui.PIPELINE:
                            self.assertIn("2_median.png", archive.namelist())
                        self.assertEqual(json.loads(archive.read("settings.json"))["method"], method)

    def test_optional_reference_and_mismatch(self):
        self.assertIn("SSIM", self.apply(gui.REAL, "Median", self.image)[2])
        with self.assertRaises(gr.Error):
            self.apply(gui.REAL, "Median", self.image[:-1])

    def test_tiny_or_missing_upload(self):
        self.image = self.image[:4]
        self.assertIn("Scores omitted", self.apply(gui.MIXED, gui.PIPELINE)[2])
        self.image = None
        with self.assertRaises(gr.Error):
            self.apply(gui.REAL, "Median")
