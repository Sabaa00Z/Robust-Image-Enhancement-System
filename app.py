"""Start both parts of the project from the repository root."""

import gradio as gr

from gui.part_a_gui import demo as enhancement
from gui.part_b_gui import demo as restoration
from gui.analysis_gui import demo as analysis

demo = gr.TabbedInterface(
    [enhancement, restoration, analysis],
    ["Part A · Enhancement", "Part B · Restoration", "Analysis"],
    title="Image Enhancement and Restoration",
)


if __name__ == "__main__":
    demo.launch()
