"""Inspect intensity, pixel adjacency and the effect of a Fourier cutoff."""

import gradio as gr

from algorithms.analysis import histogram_plot, neighborhood, spectrum
from algorithms.frequency import high_pass_filter, low_pass_filter
from algorithms.utils import convert_to_grayscale


def inspect_image(image, radius, row, col):
    if image is None:
        raise gr.Error("Upload an image first.")
    gray = convert_to_grayscale(image)
    h, w = gray.shape
    if row is None or col is None or not (0 <= row < h and 0 <= col < w):
        raise gr.Error(f"Choose row 0–{h-1} and column 0–{w-1}.")
    info = neighborhood(gray, int(row), int(col))
    low = low_pass_filter(gray, radius=int(radius))
    high = high_pass_filter(gray, radius=int(radius))
    return (f"**{w} × {h} pixels** · Intensity range **{gray.min()}–{gray.max()}**",
            gray, histogram_plot(gray), spectrum(gray), low, high, info)


with gr.Blocks() as demo:
    gr.Markdown("### Explore pixels and frequencies\nUse zero-based coordinates. "
                "Each neighbor is listed as [row, column, intensity].")
    with gr.Row():
        photo = gr.Image(label="Photo", type="numpy", height=220)
        with gr.Column():
            radius = gr.Slider(1, 200, 30, step=1, label="FFT cutoff radius")
            with gr.Row():
                row = gr.Number(value=1, minimum=0, precision=0, label="Row")
                col = gr.Number(value=1, minimum=0, precision=0, label="Column")
            button = gr.Button("Analyze image", variant="primary")
    description = gr.Markdown()
    with gr.Row():
        gray = gr.Image(label="Grayscale", format="png", interactive=False)
        histogram = gr.Image(label="Histogram · relative to peak", format="png", interactive=False)
        fft = gr.Image(label="Centered log magnitude", format="png", interactive=False)
    with gr.Row():
        low = gr.Image(label="Low pass", format="png", interactive=False)
        high = gr.Image(label="High pass · absolute value", format="png", interactive=False)
        neighbors = gr.JSON(label="Pixel neighborhood")
    button.click(inspect_image, [photo, radius, row, col],
                 [description, gray, histogram, fft, low, high, neighbors])
