# 🖼️ Image Filters App

An interactive image processing app built with **Python, OpenCV, NumPy, Matplotlib and Streamlit**.

Load an image, stack operations into a pipeline, inspect pixels and histograms, compare against the original and export the result. The project comes with two notebooks that explain every Computer Vision concept it uses.

> **Learning goal**: understand the path *Image → Pixels → Matrix → Transformation → Result* before moving on to CNNs, ResNet, YOLO and U-Net.

<!-- Add your screenshots to docs/screenshots/ and uncomment:
![Process tab](docs/screenshots/process.png)
![Compare tab](docs/screenshots/compare.png)
-->

---

## Features

**31 operations** across 8 categories, all configurable and chainable:

| Category | Operations |
|----------|------------|
| Intensity | grayscale, brightness & contrast, gamma correction, negative |
| Blur & noise | add noise (Gaussian, salt & pepper), Gaussian blur, median blur, bilateral filter |
| Sharpening & edges | sharpen (unsharp mask or kernel), convolution kernel, Sobel gradient, Canny, auto Canny |
| Thresholding & segmentation | threshold (binary, inverted, Otsu, adaptive), morphology, object contours |
| Colors | RGB/HSV/LAB/Gray spaces, channel extraction, color mask, custom HSV range, color splash |
| Histogram | equalization, CLAHE |
| Geometry | resize, rotate 90°, free rotation, flip, crop |
| Detection | faces (Haar cascade), geometric shapes, objects by color |

**The interface has 5 tabs:**

- **Process**: pick a filter with live preview, reorderable pipeline (move up, move down, remove), output and timing of every step.
- **Analyze**: dimensions, `shape`, pixel inspector (BGR/RGB/HSV/LAB values with zoom), channels, histograms with CDF, statistics and exposure diagnosis.
- **Colors**: channels of every color space, interactive HSV mask with color presets and proper handling of red (a range that wraps around 0/179).
- **Compare**: side by side, slider, difference map, overlay, MSE and PSNR.
- **Export**: PNG, JPG or WEBP with quality control, full-resolution export, pipeline recipe as JSON (download and reload).

Sidebar: upload (JPG, JPEG, PNG, BMP, WEBP) or sample images, file details, quick brightness/contrast adjustments, image display height, **Reset** button.

### Visual identity

- Turquoise gradient palette, from deep petrol `#073B41` to aqua `#7BE6DA`, on a mint-white background.
- Animated header: the gradient slowly flows, a pixel grid emerges on the right and a band of light sweeps across it like a scanner.
- Every new result appears with a "photo developing" effect (blurred and desaturated, then sharp).
- Animations are automatically disabled when the operating system requests reduced motion.
- Image height is capped (adjustable under *Display*), so portrait photos stay fully visible.

---

## Installation (Windows)

```bash
git clone https://github.com/kawtharjguirim/image-filters-app.git
cd image-filters-app

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux, activate the environment with `source .venv/bin/activate`. Python 3.11 or later is recommended.

## Usage

```bash
# Run the app (opens at http://localhost:8501)
streamlit run app.py

# Regenerate the test images in data/samples/
python scripts/generate_samples.py

# Run the tests
python -m pytest

# Open the notebooks
pip install notebook
jupyter notebook notebooks/
```

---

## Project structure

```
image-filters-app/
├── app.py                        # Streamlit interface
├── requirements.txt
├── pytest.ini
├── README.md
├── .streamlit/config.toml        # Interface theme
├── src/
│   ├── image_loader.py           # Loading, validation, ImageInfo
│   ├── filters.py                # Intensity, blurs, sharpening, Canny, thresholding, morphology, contours
│   ├── color_spaces.py           # RGB/HSV/LAB, color masks
│   ├── histogram.py              # Histograms, equalization, CLAHE, plots
│   ├── transformations.py        # Resize, rotation, flip, crop
│   ├── detection.py              # Faces, shapes, objects by color
│   ├── processing.py             # OPERATIONS registry, process_image(), pipeline, JSON recipes
│   └── utils.py                  # Conversions, export, comparison metrics and views
├── tests/                        # 293 pytest tests (modules + Streamlit interface)
├── notebooks/
│   ├── 01_traitement_image_complet.ipynb   # Every operation explained, from pixel to pipeline
│   └── 02_utiliser_les_modules.ipynb       # Using src/ as a library
├── learn/
│   └── j1_explore_pixels.py      # Day 1 exploration script
├── scripts/
│   └── generate_samples.py       # Generates the test images
└── data/
    ├── samples/                  # Sample images
    └── outputs/                  # Results (ignored by Git)
```

The notebooks and code comments are written in French; the application interface is in English.

---

## Architecture

```
Upload ─► Analysis ─► Choice of operations ─► OpenCV / NumPy ─► Processed image ─► Comparison ─► Export
```

```
app.py  ──►  processing.py  ──►  filters, color_spaces, histogram, transformations, detection
                  │
                  └──►  utils.py, image_loader.py
```

Three design decisions shape the code.

**1. A registry describes every filter and its parameters.** Each entry in `OPERATIONS` knows its function, category and parameters (type, bounds, default). The interface reads this registry to **generate the sliders and menus automatically**: `app.py` contains no filter-specific code.

```python
from src.processing import process_image, run_pipeline

blurred = process_image(image, "gaussian_blur", ksize=7)

result, history = run_pipeline(image, [
    {"op": "grayscale"},
    {"op": "gaussian_blur", "params": {"ksize": 5}},
    {"op": "canny", "params": {"low": 50, "high": 150}},
])
```

**2. No operation ever modifies its input image.** The pipeline is always replayed from the original, which guarantees the Reset button. A test checks this rule for each of the 31 operations.

**3. A single internal format.** Every loaded image is normalized to 3-channel `uint8` BGR (transparent PNG, grayscale, 16-bit…), and every operation accepts both grayscale and color input. Conversion to RGB only happens at display time.

### Adding a filter

1. Write the function in the relevant module, for example `src/filters.py`.
2. Add an entry to `_OPERATION_LIST` in `src/processing.py`:

```python
Operation("sepia", "Sepia", "Colors", flt.sepia, "Old-photo tone.",
          (_float("intensity", "Intensity", 1.0, 0.0, 1.0, 0.05),)),
```

3. Restart the app: the filter appears with its slider. The generic tests in `test_processing.py` cover it automatically.

---

## Notebooks

| Notebook | Content |
|----------|---------|
| `01_traitement_image_complet` | 18 parts: loading, pixels and BGR/RGB, grayscale, brightness/contrast, blurs, convolution and sharpening, Canny, thresholding and Otsu, contours, HSV and masks, histograms, equalization and CLAHE, geometry, comparison, saving, `process_image()`, full pipeline. Convolution and grayscale reimplemented by hand, common pitfalls demonstrated, exercises. |
| `02_utiliser_les_modules` | Using `src/`: registry, `process_image()`, direct module calls, pipelines, JSON recipes, batch processing, comparison, detection, adding a filter, running the tests. |

Both notebooks are shipped already executed, so you can read them with every figure before running them.

---

## Tests

```bash
python -m pytest            # 293 tests
python -m pytest -v tests/test_filters.py
```

The test plan covers: JPG and PNG images, very large (6000×4000) and very small (1×1) images, grayscale, transparent PNG, non-image or empty files, rejected extensions, Reset (the original is never modified), and readable exports in all three formats. `test_app.py` runs the Streamlit interface without a browser, previews every operation and checks that no French label remains in the UI.

---

## Requirements coverage

| Requirement | Implementation |
|-------------|----------------|
| Import and invalid files | `image_loader.py`, sidebar in `app.py` |
| Image analysis | `ImageInfo`, Analyze tab |
| Filters and processing | `filters.py` |
| Color spaces | `color_spaces.py`, Colors tab |
| Histograms, equalization, CLAHE | `histogram.py`, Analyze tab |
| Geometric transformations | `transformations.py` |
| Comparison, Reset, export | `utils.py`, Compare and Export tabs |
| MVP | ✅ complete |
| V2 (advanced processing) | ✅ complete |
| V3 (towards Computer Vision) | ✅ faces, shapes, objects by color; webcam, object detection and segmentation to come |

---

## Computer Vision concepts covered

Digital images and pixels, matrices and `shape (H, W, C)`, the `uint8` type and saturation, channels and BGR vs RGB, luminance, affine transforms and gamma, Gaussian and salt & pepper noise, kernels and convolution, gradients and Sobel, Canny and hysteresis, thresholding and Otsu, mathematical morphology, contours and polygon approximation, HSV and LAB, histograms and CDF, equalization and CLAHE, interpolation, rotation matrices, MSE and PSNR, lossy and lossless compression.

## Roadmap

- Webcam with real-time filters (`streamlit-webrtc`).
- Object detection with YOLO and segmentation with U-Net.
- FastAPI backend and Next.js frontend with asynchronous processing.

## Credits

`fruits.jpg`, `baboon.jpg` and `building.jpg` come from the official OpenCV samples (`samples/data`). The other images in `data/samples/` are generated by `scripts/generate_samples.py`.

---

Built by **Kawthar Jguirim**, engineering student in Data Science & AI at ESPRIM (Tunisia).
[GitHub](https://github.com/kawtharjguirim) | [LinkedIn](https://linkedin.com/in/kawthar-jguirim-585355347) | [Portfolio](https://kawthar-jguirim-portfolio.netlify.app)
