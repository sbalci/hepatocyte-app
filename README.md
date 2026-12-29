# Hepatocyte Segmentation & QC for QuPath (`hepatocyte-app`)

**Deep-learning liver H&E cell segmentation, external output import, uncertainty-aware QC, and morphometry inside [QuPath](https://qupath.github.io/).**

This repository provides a **QuPath 0.6+ extension (v0.2.0)** ([`qupath-extension-hepatocyte/`](qupath-extension-hepatocyte/)), a **Python inference & import bridge** ([`qupath/hepatocyte_qupath_inference.py`](qupath/hepatocyte_qupath_inference.py)), and **Watershed instance separation** ([`morphometry/`](morphometry/)).

Grounded in:
> Borbat A., Novikova T., Melikbekyan A., Velusamy S., Balcı S., Chamorovskaya A., Cima L., Yaroslavtsev M. *A Single-Cell Human Liver Histopathology Dataset and Multi-Observer Variability Study: Morphometric Drivers, Latent-Class Modeling, and Panel Design.* Zenodo DOI: [`10.5281/zenodo.25687678`](https://doi.org/10.5281/zenodo.25687678)

> **For research and education only — not a medical device and not validated for primary clinical diagnosis.**

---

## Key Capabilities (v0.2.0)

1. **Standardized Manuscript 5-Class Taxonomy (+ 4-Class Consolidation)**
   - `Normal hepatocyte` (`#197FCC`), `Anucleate hepatocyte` (`#FFE54C`), `Steatosis` (`#661999`), `Ballooning` (`#CC3333`), `Non-parenchymal` (`#4CB24C`), plus `Uncertain / Tie` (`#B4B4B4`).
   - Legacy class names (`Normal`, `Non-nuclear`, `Balloon dystrophy`, `Mesenchymal`) remain fully supported and auto-canonicalized.
   - Toggle **4-Class Consolidated** view (`Normal hepatocyte` + `Anucleate hepatocyte` merged) to resolve nuclear-plane ambiguity.
2. **Soft-Label Uncertainty & Exact Manuscript Morphometrics**
   - Extracts per-cell class probabilities, `Confidence`, `Margin`, `Entropy (bits)` ($H_i = -\sum_c p_c \log_2 p_c$), and `Uncertain` flags from TorchScript logits/probabilities or `.npy/.npz` tensors.
   - Computes calibrated `Area (µm²)`, `Perimeter (µm)`, `Area (ROI-norm)`, `Circularity`, and exact Green's-theorem principal-axis `Elongation`.
   - Generates **4-sheet Excel reports** (`Summary`, `Per ROI`, `Per Cell`, `Metadata`; spills to CSV above 100,000 cells).
3. **Flexible Model Input Preprocessing (`input_mode`)**
   - `grayscale` (default for `baseline-1-jit.pth`), `rgb`, or `rgb_imagenet` (for `hepatocyte-train` SMP models).
4. **External Model Output Importer (`--import-masks` & Extension Step 6)**
   - **GeoJSON** (single or project batch — **no Python required**).
   - **`hepatocyte-app` Batch Pipeline Folders** (`patches/predict_patches_mpp_adjusted`, `patches/predict_patches`, `assembled/predict`).
   - **Standalone Masks & Soft-Probability Tensors** (`.png`, `.tif`, `.tiff`, `.npy`, `.npz`).
   - **LabelMe JSON + `validation_consensus.csv`** (with consensus layer switching & embedded image extraction).
5. **Interactive Output Explorer & Cohort / LabelMe QC Export (Steps 7 & 8 — No Python required)**
   - Filter/sort cells by entropy, confidence, ballooning, or enlarged normal status (`Area_norm ≥ 1.5`), jump with auto-zoom, reclassify with keys `[1–5]` / `[Space]` / `[Del]`, and recalculate parent ROI measurements.
   - Export `cohort_roi_summary.csv`, `cohort_cell_metrics.csv`, **LabelMe JSON** (ready for odd-panel 3-pathologist validation in `label-me-qc`), and **GeoJSON**.

---

## Quick Start

### 1. Python Environment & Bridge Self-Test
```powershell
.\venv\Scripts\python.exe qupath\hepatocyte_qupath_inference.py --selftest weights\baseline-1-jit.pth
```

### 2. Install QuPath Extension (v0.2.0)
Build via `cd qupath-extension-hepatocyte && .\gradlew.bat clean build --no-daemon` and drag-and-drop `build/libs/qupath-extension-hepatocyte-0.2.0.jar` onto QuPath 0.6+. Restart QuPath.

### 3. Configure Paths
Open **`Extensions → Hepatocyte → Settings…`**, click **`📁 Select hepatocyte-app folder (auto-fill paths)…`**, verify green **`✅ Found`** badges, and close. *(Steps 6 [GeoJSON], 7 [Output Explorer], and 8 [Export] work even without Python configured.)*

---

## License & Citation

- **QuPath Extension (`qupath-extension-hepatocyte/`)**: Apache-2.0 (see [`qupath-extension-hepatocyte/CITATION.cff`](qupath-extension-hepatocyte/CITATION.cff)).
- Cite **QuPath**: Bankhead P. *et al.* Scientific Reports (2017). <https://doi.org/10.1038/s41598-017-17204-5>
- Cite the **Single-Cell Human Liver Dataset**: Borbat A. *et al.* Zenodo (2026). <https://doi.org/10.5281/zenodo.25687678>
