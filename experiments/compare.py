"""Run development comparisons or evaluate a previously frozen order."""

import argparse
import csv
from statistics import mean
from time import perf_counter

import cv2
import numpy as np

from algorithms.frequency import low_pass_filter
from algorithms.intensity import gamma_correction
from algorithms.histogram import histogram_equalization
from algorithms.metrics import evaluate_image
from algorithms.pipeline import ORDERS, run_pipeline
from algorithms.restoration import (
    gaussian_filter, laplacian_sharpen, mean_filter, median_filter, wiener_deblur,
)
from algorithms.utils import load_image, save_image
from .generate_pairs import OUTPUT, PAIRS, records


def write_table(name, rows):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def gradient(image):
    dx = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(image, cv2.CV_32F, 0, 1)
    return cv2.magnitude(dx, dy)


def candidates(problem):
    if problem in ("gaussian", "impulse"):
        for size in (3, 5, 7):
            yield f"mean_{size}", mean_filter, size
            yield f"median_{size}", median_filter, size
            yield f"gaussian_{size}", gaussian_filter, size
        for radius in (10, 30, 60):
            yield f"fft_{radius}", low_pass_filter, radius
    elif problem == "blur":
        for amount in (0.5, 1.0):
            yield f"laplacian_{amount}", laplacian_sharpen, amount
        for balance in (0.001, 0.003, 0.01):
            yield f"wiener_{balance}", lambda x, k: wiener_deblur(x, balance=k), balance
    elif problem == "uneven":
        for gamma in (0.6, 0.75, 0.9):
            yield f"gamma_{gamma}", gamma_correction, gamma
    elif problem == "mixed":
        for order in ORDERS:
            yield order, run_pipeline, order


def compare(split, frozen=None):
    rows, checks = [], []
    problems = ("gaussian", "impulse", "blur", "uneven", "mixed") if split == "dev" else ("mixed",)
    for source, _ in records(split):
        folder = PAIRS / split / source.stem
        clean = load_image(folder / "clean.png")
        edges = gradient(clean)
        for problem in problems:
            degraded = load_image(folder / f"{problem}.png")
            sample = OUTPUT / "examples" / source.stem / problem
            save_example = source.stem == "camera" or split == "test"
            if save_example:
                save_image(clean, sample / "clean.png")
                save_image(degraded, sample / "input.png")
            if split == "dev" and problem in ("gaussian", "impulse"):
                for size in (3, 5, 7):
                    manual = mean_filter(degraded, size)
                    opencv = cv2.blur(degraded, (size, size), borderType=cv2.BORDER_REFLECT_101)
                    checks.append(dict(image=source.stem, problem=problem, method=f"mean_{size}",
                                       max_error=int(cv2.absdiff(manual, opencv).max())))
                manual = histogram_equalization(degraded)
                checks.append(dict(image=source.stem, problem=problem, method="histogram",
                                   max_error=int(cv2.absdiff(manual, cv2.equalizeHist(degraded)).max())))

            def record(method, result, elapsed):
                scores = evaluate_image(clean, result)
                rows.append(dict(image=source.stem, problem=problem, method=method,
                                 **scores, gradient_MAE=float(np.abs(edges - gradient(result)).mean()),
                                 runtime_ms=elapsed))

            record("input", degraded, 0)
            methods = candidates(problem) if split == "dev" else [(frozen, run_pipeline, frozen)]
            for name, operation, parameter in methods:
                start = perf_counter()
                result = operation(degraded, parameter)
                elapsed = 1000 * (perf_counter() - start)
                if isinstance(result, dict):
                    if save_example:
                        for index, (step, stage) in enumerate(result.items(), 1):
                            save_image(stage, sample / name / f"{index}_{step}.png")
                    result = list(result.values())[-1]
                elif save_example:
                    save_image(result, sample / f"{name}.png")
                record(name, result, elapsed)

    write_table(f"{split}.csv", rows)
    if checks:
        write_table("opencv.csv", checks)
    summary = []
    for problem, method in dict.fromkeys((r["problem"], r["method"]) for r in rows):
        subset = [r for r in rows if r["problem"] == problem and r["method"] == method]
        averages = {key: round(mean(r[key] for r in subset), 5)
                    for key in ("MSE", "PSNR", "SSIM", "gradient_MAE", "runtime_ms")}
        summary.append(dict(problem=problem, method=method, images=len(subset), **averages))
    write_table(f"{split}_summary.csv", summary)
    if split == "dev":
        orders = [row for row in summary if row["method"] in ORDERS]
        print("Best mixed order by mean development SSIM:", max(orders, key=lambda r: r["SSIM"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    args = parser.parse_args()
    if args.split == "dev":
        compare("dev")
    else:
        from algorithms.pipeline import FROZEN_ORDER
        compare("test", FROZEN_ORDER)
