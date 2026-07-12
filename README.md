# WSI Cell Segmentation Pipeline

A deep learning-based pipeline for automated segmentation and morphometric analysis of whole slide images (WSI) and standard microscopy images.

---

## 📌 Overview

This repository provides an end-to-end pipeline for processing digital microscopic images. Given a path to an image (PNG, TIFF, or SVS format), the pipeline automatically:

1. **Loads** a pre-trained segmentation model from a .pth file
2. **Splits** the whole slide image into fixed-size patches
2. **Segments** each patch using a trained neural network
3. **Assembles** patches back into large canvases of fixed size (e.g. 5000×5000 px)
4. **Performs morphometry** — separates touching cells into individual instances using the Watershed algorithm and counts cells per class
5. **Saves results** as PNG images and an Excel report

---

## 🖼️ Example Results

**Instance-level morphometry visualization:**

> ![Morphometry result placeholder](assets/assembled_src_0_0_vis.png)

**Excel report preview:**

| Class             | Count |
|-------------------|-------|
| balloon_dystrophy | 8     |
| mesenchymal_cells | 0     |
| non_nuclear       | 121   |
| relatively_normal | 53    |
| steatosis         | 76    |
---

## 📁 Output Structure

After running the pipeline, results are saved in the specified `output_root` directory with the following structure:

```
output_root/
├── patches/
│   ├── source_patches/          # Original image patches
│   ├── predict_patches/         # Raw segmentation mask patches
│   └── visual_patches/          # Overlay visualizations (mask on source)
├── assembled/
│   ├── source/                  # Assembled source image canvases
│   ├── predict/                 # Assembled prediction mask canvases
│   └── visual/                  # Assembled overlay visualization canvases
└── morphometry/
    ├── *_vis.png                # Per-canvas instance segmentation visualizations
    └── morphometry_report.xlsx  # Cell counts per class
```

---

## ⚙️ Installation

**Requirements:** Python 3.10

```bash
# 1. Clone the repository
git clone https://github.com/hepatocyte-ai/hepatocyte-app.git
cd hepatocyte-app

# 2. (Optional) Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # Linux / macOS
venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Option 1 — Run via `main.py` (recommended)

The easiest way to run the pipeline is to edit `main.py` directly. Open it and modify the `input_paths` and `output_paths` lists to point to your images and desired output directories:

```python
# Path to model weights
model_path = os.path.abspath('weights/baseline-1-jit.pth')

# Input images (PNG, TIFF, or SVS)
input_paths = [
    "path/to/your/image.svs",
    "path/to/another/image.png",
]

# Corresponding output directories
output_paths = [
    "path/to/output/image_1/",
    "path/to/output/image_2/",
]
```

Then simply run:

```bash
python main.py
```

The pipeline will process all listed images sequentially.

---

### Option 2 — Use `End2EndPipeline` directly in your own script

```python
from end2end import End2EndPipeline
from utils import load_model

# Load pre-trained model
model = load_model("weights/baseline-1-jit.pth")

# Class configuration
class_names = [
    'background',
    'balloon_dystrophy',
    'mesenchymal_cells',
    'non_nuclear',
    'relatively_normal',
    'steatosis'
]
class_colors = {
    0: (0.0, 0.0, 0.0),  # black   — background
    1: (0.8, 0.2, 0.2),  # red     — balloon dystrophy
    2: (0.3, 0.7, 0.3),  # green   — mesenchymal cells
    3: (1.0, 0.9, 0.3),  # yellow  — non-nuclear
    4: (0.1, 0.5, 0.8),  # blue    — relatively normal
    5: (0.4, 0.1, 0.6),  # purple  — steatosis
}

pipeline = End2EndPipeline(
    model=model,
    image_path="path/to/your/image.svs",  # .png, .tif, or .svs
    output_root="path/to/output/",
    class_names=class_names,
    class_colors=class_colors,
    tile_size=2500,
)

pipeline.run()
```

### Supported input formats

| Format           | Description                  |
|------------------|------------------------------|
| `.png`           | Standard raster image        |
| `.tif` / `.tiff` | TIFF microscopy image (WSI)  |
| `.svs`           | Aperio SVS whole slide image |

---

## 🔬 Pipeline Details

### Step 1 — Patch-based Segmentation
The source image is split into patches of size `patch_size × patch_size` pixels. Each patch is processed through the neural network in batches. Both raw prediction masks and color-coded overlay visualizations are saved for each patch.

### Step 2 — Image Assembly
Patches are reassembled into full canvases using the `ImageAssembler` class. Canvases have a configurable size controlled by `tile_size` (e.g. 2500 px). Three sets of canvases are produced: source images, prediction masks, and visualizations.

### Step 3 — Morphometry
For each assembled canvas, touching or overlapping cell instances are separated using the **Watershed** algorithm. Each detected cell is assigned a unique instance ID and labeled on the visualization. Final cell counts per class are aggregated and exported to `morphometry_report.xlsx`.

---

## 📊 Output Files

| File                                  | Description                                      |
|---------------------------------------|--------------------------------------------------|
| `assembled/visual/*.png`              | Color-coded segmentation overlaid on source      |
| `assembled/predict/*.png`             | Raw class prediction masks                       |
| `assembled/source/*.png`              | Assembled source image tiles                     |
| `morphometry/*_vis.png`               | Instance-level visualization with cell numbering |
| `morphometry/morphometry_report.xlsx` | Cell count per class for the entire WSI          |

---

## 🧩 QuPath extension

For pathologists who work in **QuPath** as their primary tool, this repo ships a
dedicated QuPath 0.6+ extension that runs the same segmentation model on
annotations and imports the predictions back as classified polygons with
per-class counts. It lives in the [`qupath-extension-hepatocyte/`](qupath-extension-hepatocyte/)
**git submodule** (its own repository, so its releases and versioning stay
separate from this pipeline).

```bash
# Fetch the submodule (if you cloned without --recurse-submodules)
git submodule update --init qupath-extension-hepatocyte

# Build the extension JAR (requires JDK 21)
cd qupath-extension-hepatocyte
./gradlew clean build          # → build/libs/qupath-extension-hepatocyte-0.1.0.jar
```

Drag the JAR onto QuPath and restart; an `Extensions → Hepatocyte` menu appears
with **Import slides from folder** and **Run inference on selected annotations**.
The model runs *outside* QuPath via the Python bridge in [`qupath/`](qupath/), so
you point the extension at this repo's venv + model in its **Settings** dialog.

There are **two ways** to drive the QuPath workflow — pick one:

| | Where | Best for |
|---|---|---|
| Per-session Groovy menu | [`qupath/hepatocyte_menu.groovy`](qupath/) — re-run each QuPath session | The full batch loop (whole-project inference, tissue auto-detect) |
| Packaged extension | [`qupath-extension-hepatocyte/`](qupath-extension-hepatocyte/) — install the JAR once | A permanent, install-once button for per-region inference |

See **Phase 9** of [`HEPATOCYTE_APP_GUIDE.qmd`](HEPATOCYTE_APP_GUIDE.qmd) (Step 9.E)
for the full comparison, install, and release details, and
[`qupath/README.md`](qupath/README.md) for the Python bridge.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Feel free to open an issue or submit a pull request.