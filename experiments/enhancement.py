"""Evaluate Part A on the same fixed development sources as Part B."""

from statistics import mean
from time import perf_counter

import cv2

from algorithms.analysis import low_contrast, spectrum
from algorithms.degradation import uneven_illumination
from algorithms.frequency import high_pass_filter, low_pass_filter
from algorithms.histogram import histogram_equalization
from algorithms.intensity import contrast_stretching, gamma_correction
from algorithms.metrics import evaluate_image
from algorithms.utils import save_image
from .compare import write_table
from .generate_pairs import OUTPUT, load_source, records

METHODS = {
    "input": lambda x: x,
    "gamma_0.6": lambda x: gamma_correction(x, 0.6),
    "gamma_0.9": lambda x: gamma_correction(x, 0.9),
    "gamma_1.4": lambda x: gamma_correction(x, 1.4),
    "stretch": contrast_stretching,
    "equalize": histogram_equalization,
    "opencv": cv2.equalizeHist,
}


def run():
    rows = []
    for source, _ in records("dev"):
        clean = load_source(source)
        folder = OUTPUT / "enhancement"
        if source.stem == "camera":
            for label, fn in (("high", high_pass_filter), ("low", low_pass_filter)):
                for radius in (10, 30, 60):
                    filtered = fn(clean, radius)
                    save_image(filtered, folder / f"{label}_{radius}.png")
                    save_image(spectrum(filtered), folder / f"{label}_{radius}_fft.png")
        for problem, model in (("contrast", low_contrast), ("shading", uneven_illumination)):
            damaged = model(clean)
            for name, method in METHODS.items():
                start = perf_counter()
                result = method(damaged)
                elapsed = 1000 * (perf_counter() - start)
                scores = evaluate_image(clean, result)
                rows.append(dict(image=source.stem, problem=problem, method=name, **scores,
                                 runtime_ms=elapsed if name != "input" else 0))
                if source.stem == "camera":
                    save_image(result, folder / problem / f"{name}.png")
    write_table("enhancement.csv", rows)
    summary = []
    for problem in ("contrast", "shading"):
        for method in METHODS:
            group = [r for r in rows if r["problem"] == problem and r["method"] == method]
            averages = {k: round(mean(r[k] for r in group), 5)
                        for k in ("MSE", "PSNR", "SSIM", "runtime_ms")}
            summary.append(dict(problem=problem, method=method, images=len(group), **averages))
    write_table("enhancement_summary.csv", summary)


if __name__ == "__main__":
    run()
