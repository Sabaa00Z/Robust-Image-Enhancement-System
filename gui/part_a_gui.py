
import sys
from pathlib import Path

import gradio as gr
import numpy as np

# Locate project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "algorithms"))

from intensity import (
    contrast_stretching,
    image_negative,
    gamma_correction,
    log_transformation
)

from histogram import histogram_equalization

from frequency import (
    low_pass_filter,
    high_pass_filter,
    high_boost_filter
)


def process_image(image, method, parameter):

    if image is None:
        raise gr.Error("Please upload an image first.")

    # Convert uploaded RGB image to grayscale
    if image.ndim == 3:
        image = np.mean(image[:, :, :3], axis=2)

    image = np.clip(image, 0, 255).astype(np.uint8)

    if method == "Contrast Stretching":
        result = contrast_stretching(image)

    elif method == "Negative":
        result = image_negative(image)

    elif method == "Gamma Correction":
        result = gamma_correction(image, gamma=parameter)

    elif method == "Log Transformation":
        result = log_transformation(image)

    elif method == "Histogram Equalization":
        result = histogram_equalization(image)

    elif method == "Low Pass Filter":
        result = low_pass_filter(image, radius=int(parameter))

    elif method == "High Pass Filter":
        result = high_pass_filter(image, radius=int(parameter))

    elif method == "High Boost Filter":
        result = high_boost_filter(image, A=parameter)

    else:
        result = image.copy()

    return result


with gr.Blocks(title="Image Enhancement System") as demo:

    gr.Markdown(
        """
        # Image Enhancement System
        ### Part A – Digital Image Processing

        Upload an image, select an enhancement algorithm,
        and compare the processed result.
        """
    )

    with gr.Row():

        with gr.Column():
            input_image = gr.Image(
                label="Upload Original Image",
                type="numpy"
            )

            method = gr.Dropdown(
                choices=[
                    "Contrast Stretching",
                    "Negative",
                    "Gamma Correction",
                    "Log Transformation",
                    "Histogram Equalization",
                    "Low Pass Filter",
                    "High Pass Filter",
                    "High Boost Filter"
                ],
                value="Contrast Stretching",
                label="Select Algorithm"
            )

            parameter = gr.Slider(
                minimum=0.1,
                maximum=100,
                value=1.5,
                step=0.1,
                label="Parameter (Gamma / Radius / A)"
            )

            process_button = gr.Button(
                "Apply Enhancement",
                variant="primary"
            )

        with gr.Column():
            output_image = gr.Image(
                label="Processed Image",
                type="numpy"
            )

    process_button.click(
        fn=process_image,
        inputs=[input_image, method, parameter],
        outputs=output_image
    )


if __name__ == "__main__":
    demo.launch()
