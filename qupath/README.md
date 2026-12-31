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

## Physical calibration safety

The model training spacing (`target_mpp`, default 0.25 µm/pixel) is **not**
the source slide spacing. Live ROI inference now requires finite, positive
OpenSlide level-0 `openslide.mpp-x` and `openslide.mpp-y`. The scalar
resampling and measurement implementation supports square pixels only;
values differing by more than a relative tolerance of 1e-6 stop the request.
Missing/invalid axes also stop the request (exit code 2), rather than assuming
an objective or the model target. Check the original slide metadata or obtain
verified calibration before retrying. No new GeoJSON or Excel result is
written on this error. Valid outputs retain both source axes, the common
scalar, calibration provenance, and the separate model target in metadata.

For a fixed 20 × 20 level-0-pixel contour:

| Acquired spacing | 512-pixel model input at 0.25 µm/px | Area | Perimeter |
|---|---|---|---|
| 0.50 × 0.50 µm/px | 256 × 256 source pixels | 100 µm² | 40 µm |
| 0.25 × 0.25 µm/px | 512 × 512 source pixels | 25 µm² | 20 µm |
| Missing axis or unequal X/Y | rejected | not reported | not reported |

The old fallback could report 25 µm² for the first contour when metadata
were missing, and sample a different physical field. This synthetic example
isolates unit conversion, not a change in segmentation accuracy. The
bridge does not establish which pipeline generated manuscript measurements
or whether the manuscript's acquisition calibration was correct.

For all three external Python import modes, provide explicit finite positive
`mpp_um` for the **destination coordinate grid** (not the model target or
the resized mask grid). If a 10 × 10 mask-pixel polygon has
`scale_factor: 2` and is mapped to a 0.25 µm/px destination, its area is
25 µm². The bridge records caller-provided calibration but cannot establish
its provenance from a scalar alone. In particular, the separately maintained
v0.2.0 extension's import wizard can supply its own configured fallback;
this patch does not change that wizard or the pinned extension JAR. Verify
the original calibration before using imported physical measurements.

Model-free regression suite (requires the bridge's Python dependencies,
but no slides, weights or QuPath GUI):

```powershell
.\venv\Scripts\python.exe -m unittest discover -s qupath -p test_calibration.py
```
