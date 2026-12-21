
# Robust Image Enhancement and Restoration System

## Project Description
A classical Digital Image Processing system designed to
enhance and restore degraded images using Python and NumPy.

## Technologies
- Python
- NumPy
- OpenCV
- Matplotlib
- SciPy
- Scikit-image
- Gradio

## Team Responsibilities

### Student A – Image Enhancement
- Image Analysis
- Gamma Correction
- Contrast Stretching
- Histogram Equalization
- Frequency Domain Filtering
- FFT, Low-Pass and High-Pass Filters

### Student B – Image Restoration
- Image Degradation
- Gaussian Noise
- Salt and Pepper Noise
- Blur and Uneven Illumination
- Mean Filter
- Median Filter
- Gaussian Filter
- Laplacian
- Convolution from Scratch

### Shared Responsibilities
- Dataset Collection
- Experimental Evaluation
- MSE, PSNR and SSIM
- Final Processing Pipeline
- Interactive Application
- Technical Report

## Project Structure
- algorithms/
- dataset/
- notebooks/
- experiments/
- gui/
- outputs/

## Project Status
In Progress

## Run the combined application

Use Python 3.12 from the repository root. The separate application requirements
avoid installing the notebook and Windows-specific packages in the original
environment export. The original Part A script and algorithms are unchanged.

```bash
python -m venv .venv
# Activate on Linux/macOS
source .venv/bin/activate
# Or in Windows PowerShell use .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
python app.py
```

Open the local URL printed by Gradio. The first tab runs Part A. In **Part B**,
upload a photo. Use **Already degraded** for a real input, with an optional
pixel-aligned reference of the same dimensions. For a controlled experiment,
choose a simulation instead. The uploaded grayscale image becomes the reference.
For instance, select **Salt and pepper**, **Median**, and width 3. Compare width
7 without changing the seed. Select **Mixed noise + uneven light** and **Mixed
pipeline** to reproduce the order chosen on the development set.

**Apply restoration** shows the input, output and filter runtime. Download the
ZIP for lossless PNGs, active settings and available scores. Each run is also
saved locally under `outputs/Part_B_Results/runs/`. These archives can contain
your uploaded photos and are ignored by Git. Scores require a clean reference
and at least 7 pixels per side for the shared SSIM implementation.

[شرح الجزء B بالعربية مع صور التجارب والمناقشة](docs/part_b_ar.pdf)

## Reproduce Part B

Run these commands from the project root in the same environment. No sample
downloads or notebook execution are required after installing dependencies.

```bash
python -m unittest discover -s tests -v
python -m experiments.generate_pairs dev
python -m experiments.compare dev
python -m experiments.generate_pairs test
python -m experiments.compare test
python -m experiments.figures
```

- [Source manifest and seeds](dataset/part_b.csv) cover 16 development, 10 held-out
  and 4 unpaired images. [Source notes](dataset/part_b_sources.md) explain the
  provenance and processing. Generated PNG pairs go to `dataset/part_b_pairs/`.
- [Development results](outputs/Part_B_Results/dev_summary.csv) compare mean,
  median, Gaussian, ideal FFT low-pass, sharpening, Wiener deconvolution, gamma
  correction and three mixed-noise orders. [OpenCV checks](outputs/Part_B_Results/opencv.csv)
  include every border pixel. The script reports the best order without rewriting code.
- [Test results](outputs/Part_B_Results/test_summary.csv) evaluate only the frozen
  mixed pipeline in `algorithms/pipeline.py`. The other test degradations are
  available for inspection. The companion files `dev.csv` and `test.csv` contain
  per-image results. The timer surrounds the operation alone. Input rows use zero
  for runtime. Timing varies across runs.
- Re-running experiments replaces corresponding output tables and examples.
  [Arabic report source](docs/part_b.html) can be opened in a browser and printed
  to A4. Its tables describe the recorded run. The source and generated PDF
  are a Part B draft for the team report.

### Contribution and AI assistance

Part A provides the original enhancement tab, frequency and intensity functions,
image utilities and reference metrics. The Part B branch adds noise and blur
models, spatial filtering, deblurring, the mixed pipeline, integration, sample
splits, experiments, tests and a report draft. OpenAI Codex assisted in writing
and testing this implementation, running the experiments and preparing the
documentation. The image operations use classical algorithms.
