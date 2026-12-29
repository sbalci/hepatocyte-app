# QuPath Project Setup Guide

How to create and populate a QuPath project for the `hepatocyte-app` v0.2.0 workflow.

## Recommended Folder Layout

| Path (Example) | Contents |
| :--- | :--- |
| `K:\hepatocyte-app\` | Repository (`qupath/`, `morphometry/`, `weights/`, `venv/`) |
| `K:\liver-slides\` | Whole-slide images (`.svs`, `.tif`, `.tiff`, `.ndpi`, `.mrxs`, `.scn`, `.bif`) |
| `K:\hepatocyte-app-qupath\` | QuPath project folder (`project.qpproj`, `classifiers/classes.json`, `config/hepatocyte_config.json`, `reports/`) |

## Setup (Using the QuPath Extension v0.2.0)

1. Launch **QuPath 0.6+**.
2. Drag-and-drop `qupath-extension-hepatocyte-0.2.0.jar` onto QuPath and restart.
3. Open **`Extensions → Hepatocyte → Settings…`**, click **`📁 Select hepatocyte-app folder (auto-fill paths)…`**, verify green **`✅ Found`** badges, and close.
4. Create/open a project (`File → Project → Create project` or `Open project…`).
5. Run **`1. Import slides from folder…`**.

## Typical Workflows

- **Live Model Inference**: Run Step **2** (or **3** for whole project) to detect tissue, then Step **4** (or **5** for whole project) to segment with soft-label uncertainty & manuscript morphometrics.
- **Using Outputs from External Models**: Run Step **6. Import external model outputs…** (supports GeoJSON without Python, `hepatocyte-app` pipeline folders, `.png/.tif/.npy/.npz` masks/probability tensors, and LabelMe JSON + `validation_consensus.csv`).
- **Visual QC & Review**: Run Step **7. Review & QC model outputs…** to toggle 5-class / 4-class consolidated views, jump to the most uncertain / ballooning cells, and reclassify with keys `[1–5]`, `[Space]`, `[Del]`, `[←/→]`.
- **Export & Odd-Panel Validation**: Run Step **8. Export cohort report & LabelMe QC package…** to export cohort CSVs, GeoJSON, or LabelMe JSON for 3-pathologist blinded validation in `label-me-qc`.
