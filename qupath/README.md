# QuPath Integration Scripts (`qupath/`)

Python inference & external output import bridge plus standalone Groovy scripts for running `hepatocyte-app` models and reviewing outputs in QuPath.

## Recommended Installation: QuPath Extension JAR (v0.2.0)

Install `qupath-extension-hepatocyte-0.2.0.jar` (drag-and-drop onto QuPath 0.6+ → restart) to get the full **8-step `Extensions → Hepatocyte` menu**:
1. Import slides from folder…
2. Auto-detect tissue (current slide)
3. Auto-detect tissue (whole project)…
4. Run model inference on selected annotations…
5. Run model inference on whole project…
6. Import external model outputs (GeoJSON / Masks / Pipeline / LabelMe)…
7. Review & QC model outputs (Interactive Explorer)…
8. Export cohort report & LabelMe QC package…

## CLI Modes for `hepatocyte_qupath_inference.py`

### 1. Environment & Model Self-Test
```powershell
.\venv\Scripts\python.exe qupath\hepatocyte_qupath_inference.py --selftest weights\baseline-1-jit.pth
```

### 2. Live ROI Inference
```powershell
.\venv\Scripts\python.exe qupath\hepatocyte_qupath_inference.py <request.json> <output.geojson>
```
Optional request fields (all backward-compatible):
- `label_scheme`: `"manuscript"` (default) or `"legacy"`
- `input_mode`: `"grayscale"` (default for `baseline-1-jit.pth`), `"rgb"`, or `"rgb_imagenet"`
- `entropy_threshold`: float in bits (default `1.0`)
- `confidence_threshold`: float in `[0, 1]` (default `0.60`)
- `output_xlsx_path`: writes a 4-sheet report (`Summary`, `Per ROI`, `Per Cell`, `Metadata`; spills `Per Cell` to CSV above 100,000 rows)

### 3. External Model Output Import (`--import-masks`)
```powershell
.\venv\Scripts\python.exe qupath\hepatocyte_qupath_inference.py --import-masks <import_request.json> <output.geojson>
```
Supported `mode` values in `<import_request.json>`:
- `"pipeline_dir"`: `hepatocyte-app` batch output (`patches/predict_patches*`, `assembled/predict`)
- `"mask_file"`: `.png`, `.tif`, `.tiff`, `.npy`, `.npz` (3D logit/probability tensors automatically produce per-cell probabilities & Shannon entropy)
- `"labelme_json"`: LabelMe `.json` + optional `validation_consensus.csv` + optional `extract_image_path`
