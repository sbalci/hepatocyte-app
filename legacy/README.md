# Legacy Standalone Pipeline & Cohort Viewer

This directory archives the standalone Python batch pipeline (originally forked from [`hepatocyte-ai/hepatocyte-app`](https://github.com/hepatocyte-ai/hepatocyte-app)), the Flask/OpenSeadragon web cohort viewer, and the FileMaker database loader.

> **Using QuPath?** Everything needed to run hepatocyte segmentation directly inside **QuPath 0.6+** lives in the main repository root (`../qupath/` and `../qupath-extension-hepatocyte/`). See the main [`README.md`](../README.md) for the QuPath Quick Start guide.

---

## Contents of `legacy/`

| File / Folder | Purpose |
|---|---|
| `main.py` | Batch WSI discovery and processing entry point |
| `end2end.py` | `End2EndPipeline` (patch segmentation → canvas assembly → Watershed morphometry) |
| `segmentation/` | Patch-based TorchScript segmentation pipeline |
| `image_tools/` | Whole-slide and raster image iterators, canvas assembler, and overlay visualizer |
| `morphometry/` | Full morphometry module including `InstanceVisualizer` and `Reporter` |
| `viewer/` | Flask cohort web server (`server.py`), static DZI builder (`build_viewer.py`), and MPP rerun script (`rerun_with_mpp.py`) |
| `filemaker_io.py` | FileMaker Pro `.fmp12` export/ODBC reader |
| `utils.py` | TorchScript model loader helper |
| `requirements.txt` | Full dependency list including `flask`, `matplotlib`, and `tqdm` |
| `HEPATOCYTE_APP_GUIDE.qmd` / `.html` | Original 9-phase developer & cohort pipeline walkthrough |
| `assets/assembled_src_0_0_vis.png` | Example assembled morphometry canvas |

## Running the Legacy Batch Pipeline or Web Viewer

Run commands from the `legacy/` directory using the repository's virtual environment:

```bash
cd legacy
../venv/Scripts/python.exe -m pip install -r requirements.txt

# Run the standalone batch pipeline
../venv/Scripts/python.exe main.py --list

# Launch the standalone Flask cohort viewer
../venv/Scripts/python.exe viewer/server.py
```

