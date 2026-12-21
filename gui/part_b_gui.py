"""Gradio controls and lossless experiment export for Part B."""

import csv
import io
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile

import cv2
import gradio as gr
import numpy as np

from algorithms import degradation as deg
from algorithms import restoration as restore
from algorithms.intensity import gamma_correction
from algorithms.metrics import evaluate_image
from algorithms.pipeline import FROZEN_ORDER, run_pipeline
from algorithms.utils import convert_to_grayscale

RUNS = Path(__file__).resolve().parents[1] / "outputs" / "Part_B_Results" / "runs"
REAL = "Already degraded"
MIXED = "Mixed noise + uneven light"
PIPELINE = "Mixed pipeline"
PROBLEMS = [REAL, "Gaussian noise", "Salt and pepper", "Gaussian blur", "Uneven light", MIXED]
SPATIAL = ["Median", "Mean (NumPy)", "Gaussian"]
METHODS = [*SPATIAL, "Laplacian", "Wiener", "Gamma", PIPELINE]
RANDOM_MODELS = ("Gaussian noise", "Salt and pepper", MIXED)


def export_run(images, settings, rows):
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"restoration-{uuid4().hex}.zip"
    with ZipFile(path, "w") as archive:
        for name, image in images.items():
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise OSError(f"Unable to encode {name}.")
            archive.writestr(f"{name}.png", encoded.tobytes())
        archive.writestr("settings.json", json.dumps(settings, indent=2))
        if rows:
            table = io.StringIO()
            writer = csv.writer(table)
            writer.writerow(["Stage", "MSE", "PSNR", "SSIM"])
            writer.writerows(rows)
            archive.writestr("metrics.csv", table.getvalue())
    return str(path)


def process_restoration(image, reference, problem, method, size, sigma, amount,
                        noise, density, blur, strength, seed, balance, gamma):
    if image is None:
        raise gr.Error("Upload an image first.")
    original = convert_to_grayscale(image)
    if problem != REAL:
        reference = original
    elif reference is not None:
        reference = convert_to_grayscale(reference)
        if reference.shape != original.shape:
            raise gr.Error("The clean reference must match the input dimensions.")

    if problem in RANDOM_MODELS and (seed is None or seed < 0 or int(seed) != seed):
        raise gr.Error("Enter a nonnegative integer seed.")
    if method in SPATIAL and (size is None or int(size) != size):
        raise gr.Error("Enter an odd kernel width.")
    size = int(size) if method in SPATIAL else None
    seed = int(seed) if problem in RANDOM_MODELS else None
    models = {
        REAL: lambda: original,
        "Gaussian noise": lambda: deg.gaussian_noise(original, noise, seed),
        "Salt and pepper": lambda: deg.salt_and_pepper(original, density, seed),
        "Gaussian blur": lambda: deg.gaussian_blur(original, blur),
        "Uneven light": lambda: deg.uneven_illumination(original, strength),
        MIXED: lambda: deg.mixed_degradation(original, seed),
    }
    if problem not in models:
        raise gr.Error("Select an input condition.")
    try:
        degraded = models[problem]()
    except ValueError as error:
        raise gr.Error(str(error)) from error
    methods = {
        "Median": lambda: restore.median_filter(degraded, size),
        "Mean (NumPy)": lambda: restore.mean_filter(degraded, size),
        "Gaussian": lambda: restore.gaussian_filter(degraded, size, sigma),
        "Laplacian": lambda: restore.laplacian_sharpen(degraded, amount),
        "Wiener": lambda: restore.wiener_deblur(degraded, blur, balance),
        "Gamma": lambda: gamma_correction(degraded, gamma),
        PIPELINE: lambda: run_pipeline(degraded, FROZEN_ORDER),
    }
    try:
        start = perf_counter()
        result = methods[method]()
        elapsed = 1000 * (perf_counter() - start)
    except (KeyError, ValueError, cv2.error) as error:
        raise gr.Error(f"Check the selected parameters. {error}") from error

    images = {"input": degraded}
    if isinstance(result, dict):
        for index, (name, stage) in enumerate(result.items(), 1):
            images[f"{index}_{name}"] = stage
        result = list(result.values())[-1]
    images["restored"] = result
    rows = []
    report = f"**Processing time** {elapsed:.2f} ms\n\n"
    if reference is not None:
        images["reference"] = reference
    if reference is None:
        report += "No reference supplied. Inspect residual noise, edge detail and halos visually."
    elif min(reference.shape) < 7:
        report += "The shared SSIM metric needs at least 7 × 7 pixels. Scores omitted."
    else:
        report += "| Stage | MSE ↓ | PSNR (dB) ↑ | SSIM ↑ |\n|---|---:|---:|---:|\n"
        for stage in ("input", "restored"):
            with np.errstate(divide="ignore"):
                scores = evaluate_image(reference, images[stage])
            rows.append([stage, scores["MSE"], scores["PSNR"], scores["SSIM"]])
            report += f"| {stage} | {scores['MSE']:.2f} | {scores['PSNR']:.2f} | {scores['SSIM']:.4f} |\n"
    settings = dict(problem=problem, method=method, runtime_ms=elapsed)
    parameters = [size, sigma, amount, noise, density, blur, strength, seed, balance, gamma]
    for (key, active), value in zip(controls(problem, method).items(), parameters, strict=True):
        if active:
            settings[key] = value
    if method == PIPELINE:
        settings["pipeline"] = dict(order=FROZEN_ORDER, gamma=0.75, size=3, sigma=0.8)
    if problem == MIXED:
        settings["mixed"] = dict(shading=0.6, noise_sigma=12, density=0.04, impulse_seed=seed + 1)
    return degraded, result, report, export_run(images, settings, rows)


def controls(problem, method):
    """Keep exported parameters consistent with the visible controls."""
    return {
        "kernel_size": method in SPATIAL,
        "filter_sigma": method == "Gaussian",
        "laplacian_amount": method == "Laplacian",
        "noise_sigma": problem == "Gaussian noise",
        "density": problem == "Salt and pepper",
        "blur_sigma": problem == "Gaussian blur" or method == "Wiener",
        "shading": problem == "Uneven light",
        "seed": problem in RANDOM_MODELS,
        "wiener_balance": method == "Wiener",
        "gamma": method == "Gamma",
    }


def visibility(problem, method):
    flags = [problem == REAL, *controls(problem, method).values(), method == PIPELINE]
    return [gr.update(visible=flag) for flag in flags]


with gr.Blocks() as demo:
    gr.Markdown(
        "### Restore a grayscale image\n"
        "Upload a damaged photo, or choose a simulation to use your upload as the clean reference. "
        "Try **Median** for impulse noise, **Gaussian** for grain, or **Wiener** for Gaussian blur."
    )
    with gr.Row():
        with gr.Column():
            image = gr.Image(label="Upload photo", type="numpy", height=240)
            problem = gr.Dropdown(PROBLEMS, value=REAL, label="Input condition")
            reference = gr.Image(label="Optional aligned clean reference", type="numpy", height=150)
            noise = gr.Slider(0, 80, 20, step=1, label="Noise standard deviation", visible=False)
            density = gr.Slider(0, 1, 0.05, step=0.01, label="Impulse probability", visible=False)
            strength = gr.Slider(0, 1, 0.6, step=0.05, label="Shading strength", visible=False)
            seed = gr.Number(value=42, minimum=0, precision=0, label="Random seed", visible=False)
        with gr.Column():
            method = gr.Dropdown(METHODS, value="Median", label="Restoration method")
            size = gr.Slider(3, 11, 3, step=2, label="Kernel width (pixels)")
            sigma = gr.Slider(0.1, 5, 1, step=0.1, label="Filter sigma", visible=False)
            amount = gr.Slider(0, 2, 0.5, step=0.1, label="Sharpening strength", visible=False)
            blur = gr.Slider(0.5, 5, 1.5, step=0.1, label="Blur sigma (simulated or estimated)", visible=False)
            balance = gr.Slider(0.001, 0.1, 0.003, step=0.001, label="Wiener regularization", visible=False)
            gamma = gr.Slider(0.1, 3, 0.75, step=0.05, label="Gamma", visible=False)
            note = gr.Markdown("Fixed order · Gamma 0.75 → Median 3×3 → Gaussian 3×3 (σ 0.8)", visible=False)
            submit = gr.Button("Apply restoration", variant="primary")
            report = gr.Markdown()
            download = gr.File(label="PNG images, settings and available scores")
    with gr.Row():
        before = gr.Image(label="Before restoration", format="png", interactive=False)
        after = gr.Image(label="After restoration", format="png", interactive=False)

    gr.on([problem.change, method.change], visibility, [problem, method],
          [reference, size, sigma, amount, noise, density, blur, strength, seed, balance, gamma, note],
          queue=False)
    submit.click(process_restoration,
                 [image, reference, problem, method, size, sigma, amount, noise, density,
                  blur, strength, seed, balance, gamma],
                 [before, after, report, download])
