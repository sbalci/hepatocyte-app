# CLAUDE.md

This file provides guidance to Claude Code (`claude.ai/code`) and other AI coding assistants when working with code in this repository.

## Repository Layout (`main` vs `legacy`)

This repository is focused on **running hepatocyte segmentation models and exploring/QC'ing/exporting outputs inside QuPath**:

- **`qupath-extension-hepatocyte/`** (Git submodule: `sbalci/qupath-extension-hepatocyte`) — Permanent **QuPath 0.6+ Java/Groovy extension v0.2.0** (`io.github.sbalci.qupath.hepatocyte`). Installs the 8-step `Extensions → Hepatocyte` menu with bundled Groovy scripts under `src/main/resources/scripts/`.
- **`qupath/`** — Python inference & external output import bridge (`hepatocyte_qupath_inference.py`) plus standalone Groovy scripts.
- **`morphometry/`** — Watershed cell instance separation (`CellCounter`, `CellCounterConfig`, `ClassConfig`, `MaskPreprocessor`, `WatershedSeparator`) imported by `qupath/hepatocyte_qupath_inference.py`.
- **`weights/`** — Local directory for the TorchScript checkpoint `baseline-1-jit.pth` (gitignored).
- **`legacy/`** — Archived upstream standalone batch WSI pipeline, Flask/OpenSeadragon cohort viewer, FileMaker loader, and development guide.

> **External Workshop Compatibility Invariant**: The Turkish QuPath Workshop (`d:\qupath-workshop\handson\scripts\yardimci-hepatosit-sihirbaz.groovy`) downloads `https://github.com/sbalci/hepatocyte-app/archive/refs/heads/main.zip` and looks for `qupath/hepatocyte_qupath_inference.py` and `morphometry/` at those exact paths in `main`. Never rename or move `qupath/hepatocyte_qupath_inference.py` or `morphometry/`.

---

## Build & Verification Commands

### Python Bridge Self-Test
```powershell
.\venv\Scripts\python.exe qupath\hepatocyte_qupath_inference.py --selftest weights\baseline-1-jit.pth
```

### Sample ROI Smoke Test
```powershell
.\venv\Scripts\python.exe qupath\hepatocyte_qupath_inference.py qupath\test_request.json qupath\test_result.geojson
```

### External Output Importer (`--import-masks`)
```powershell
.\venv\Scripts\python.exe qupath\hepatocyte_qupath_inference.py --import-masks <import_request.json> <output.geojson>
```

### QuPath Extension JAR Build
```powershell
cd qupath-extension-hepatocyte
.\gradlew.bat clean build --no-daemon
```
Produces `qupath-extension-hepatocyte/build/libs/qupath-extension-hepatocyte-0.2.0.jar`.

---

## QuPath Extension v0.2.0 Architecture (8-Step Menu)

1. **`1. Import slides from folder…`** (`import-slides.groovy`) — Recursive WSI import + `Brightfield (H&E)`. Idempotent.
2. **`2. Auto-detect tissue (current slide)`** (`detect-tissue-slide.groovy`) — MPP-aware `SimpleTissueDetection2` (≥ 1 model patch).
3. **`3. Auto-detect tissue (whole project)…`** (`detect-tissue-project.groovy`) — Per-slide MPP-aware batch tissue detection.
4. **`4. Run model inference on selected annotations…`** (`run-inference.groovy`) — Interactive wizard emitting manuscript 5-class polygons, soft-label probabilities, Shannon entropy, Green's-theorem morphometrics, 4-class summaries, and 4-sheet Excel report (`Summary`, `Per ROI`, `Per Cell`, `Metadata`).
5. **`5. Run model inference on whole project…`** (`run-inference-project.groovy`) — Batch inference across project; idempotent via `Hepatocyte: total`.
6. **`6. Import external model outputs…`** (`import-outputs.groovy`) — 4-tab importer: GeoJSON (no Python), `hepatocyte-app` pipeline folders, masks / soft-probability tensors (`.png/.tif/.npy/.npz`), and LabelMe JSON + `validation_consensus.csv`.
7. **`7. Review & QC model outputs (Interactive Explorer)…`** (`review-outputs.groovy`) — Non-modal explorer with 5-class / 4-class toggle, entropy/confidence/ballooning/enlarged-normal filter & sort, auto-zoom jump, `[1–5]`/`[Space]`/`[Del]`/`[←/→]` keyboard QC, and ROI recalculation.
8. **`8. Export cohort report & LabelMe QC package…`** (`export-outputs.groovy`) — Pure-Java export to `cohort_roi_summary.csv`, `cohort_cell_metrics.csv`, LabelMe JSON (for `label-me-qc` odd-panel validation), and GeoJSON.

### Key Invariants (Do Not Break)
- **Dual taxonomy & candidate annotation filter**: All Groovy scripts treat BOTH manuscript (`Normal hepatocyte`, `Anucleate hepatocyte`, `Steatosis`, `Ballooning`, `Non-parenchymal`, `Uncertain / Tie`) AND legacy (`Normal`, `Non-nuclear`, `Balloon dystrophy`, `Mesenchymal`) names (plus lowercase technical keys) as prediction classes, never as candidate input ROIs.
- **Idempotency sentinel**: Whole-project batch inference skips any annotation that already has `!Double.isNaN(ann.getMeasurementList().get('Hepatocyte: total'))`.
- **Backward-compatible CLI & request schema**: All new `request.json` fields (`label_scheme`, `input_mode`, `entropy_threshold`, `confidence_threshold`) are optional with defaults matching prior behavior (`grayscale` input preprocessing for `baseline-1-jit.pth`).
- **Locale-safe formatting & Groovy string rules**: Always pass `java.util.Locale.US` to `String.format`, use `qupath.lib.io.GsonTools` / `com.google.gson.*` instead of `groovy.json.*`, and coerce `GString` values via `.toString()` where `ProcessBuilder`, `Preferences`, `MeasurementList`, or `Gson` expects `java.lang.String`.
