# Part B sources and experiment log

The paths in [part_b.csv](part_b.csv) have three origins. The script reads the
files directly so it can run offline with the application requirements.

- `repo/` maps to this [project's dataset at 4f6f6d4](https://github.com/Sabaa00Z/Robust-Image-Enhancement-System/tree/4f6f6d4/dataset).
  The five original files have no upstream attribution in the checkout.
  Confirm their sources and reuse terms before redistribution.
- `skimage/` maps to the [scikit-image 0.26.0 sample data](https://scikit-image.org/docs/0.26.x/api/skimage.data.html).
  See the individual entries there for creators and usage terms. The motorcycle
  image is the left view from the [Middlebury 2014 stereo benchmark](https://vision.middlebury.edu/stereo/data/scenes2014/).
  The right view is excluded. Only the grayscale chessboard is used. The clock
  already exhibits motion blur and is unpaired. The set includes photographic,
  texture and graphic targets to stress different edges. It is a small benchmark.
- `matplotlib/` maps to the [Matplotlib sample archive](https://github.com/matplotlib/matplotlib/tree/v3.11.2/lib/matplotlib/mpl-data/sample_data).
  The Grace Hopper portrait is a US Navy photograph.

## Recorded procedure

1. Fix the split at the source level. Convert to grayscale, preserve aspect ratio,
   cap the longest side at 384 pixels and use area interpolation. Decode the
   77 MP panorama at quarter resolution first. The reference is the resulting
   image before synthetic corruption.
2. For seed s, generate Gaussian noise with standard deviation 20 using s,
   impulse noise with probability 0.05 using s+1, Gaussian blur with sigma 1.5,
   and a horizontal gain ramp from 0.4 to 1. The mixed case uses the same ramp,
   then Gaussian noise with sigma 12 using s+2 and impulse noise with probability
   0.04 using s+3. In the GUI use s+2 as the mixed seed to match a generated pair
   uploaded as its clean grayscale PNG.
3. Run all development candidates on identical inputs. The metrics use range
   255 and grayscale SSIM. Gradient MAE is the mean absolute difference between
   Sobel gradient magnitudes. Summaries give every source equal weight. The
   maximum mean mixed SSIM selected gamma 0.75, median width 3, Gaussian width 3
   with sigma 0.8, in that order. This choice was frozen in commit 632815a.
4. Run only this order on the ten held-out mixed inputs. Mean SSIM changed from
   0.30429 to 0.69647. Inspect text and stars for lost structure. For unpaired
   images inspect grain, halos, edge sharpness, shadows and clipping visually.
   No unpaired image contributes to a reference metric. See the
   [report](../docs/part_b_ar.pdf) for visual examples and failure cases.
