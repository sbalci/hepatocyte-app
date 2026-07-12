# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

For a long-form narrative walkthrough intended for **both pathologists and computer scientists**, see `HEPATOCYTE_APP_GUIDE.qmd` at the repo root. It is the canonical end-user guide; this file is the terse context for automated sessions. Keep the two in sync — when you change setup steps, data layout, or the pipeline's public surface here, update the corresponding phase in the `.qmd` as well.

## Pathologist viewer — TWO modes (cohort backend vs static snapshot)

The viewer has two operating modes. **Use the cohort backend (Phase 8) for daily review** unless you specifically need a self-contained zip-and-email artifact for one case (Phase 7 static).

### Daily mode: cohort backend (`viewer/server.py`, Phase 8 in the guide)

Single Flask app that serves the entire cohort with **zero pre-generated tile files**:

- `GET /` — cohort index (Jinja template at `viewer/templates/index.html`) listing every processed case under `K:\liver-tru-cut-medical\data\hepatocyte-app-pipeline-output\<case>\<slide>\` with sortable cards.
- `GET /case/<case>/<slide>/` — per-case viewer (same `viewer.html` from Phase 7).
- `GET /case/<case>/<slide>/source_files/<level>/<col>_<row>.jpeg` — JPEG tile from `openslide.deepzoom.DeepZoomGenerator.get_tile()`, encoded in memory. ~5–10 ms per tile.
- `GET /case/<case>/<slide>/visual_files/<level>/<col>_<row>.png` — RGBA PNG tile built on-the-fly from `patches/predict_patches/predict_<x>_<y>.png` + class LUT. Class indices are downsampled with NEAREST so they survive resize.
- `GET/POST /case/<case>/<slide>/notes.json` — server-side pathologist notes (replaces localStorage).
- Cases discovered by walking `pipeline-output/` for `morphometry/morphometry_report.xlsx` (the natural sentinel from `main.py`). Discovery runs on every index load — new slides appear without restarting.

**openslide is not thread-safe**: each `Case` has a `threading.Lock` and source-tile requests serialize on it. Per-case state is held in `@lru_cache(maxsize=8)` so the SVS isn't reopened on every tile request.

**Already-implemented performance layers** (don't re-add): `@lru_cache(maxsize=2000)` in-process tile-bytes cache (`cached_source_tile`, `cached_visual_tile`), `Cache-Control: public, max-age=31536000, immutable` HTTP headers on tile responses, `JPEG_QUALITY=80`, PNG `compress_level=3`. Combined, the first hit to a tile is ~10-140 ms, every subsequent hit is ~3 ms (LRU) or 0 ms (browser cache).

**Three optimization knobs documented but NOT implemented** (see Phase 8 Step 8.7 in `HEPATOCYTE_APP_GUIDE.qmd`, "Three optimizations on the shelf"): (1) pool of openslide handles per case to break the per-case lock contention on cold tile bursts, (2) pre-warm low DZI levels at server startup so cohort-card → click → viewer feels instant, (3) `compress_level=1` for visual PNG encoding. Each section in the guide includes the rationale, the code sketch, the cost, and when to actually pull the trigger. Pick them up if profiling shows a real bottleneck — don't speculatively add.

Run as `venv\Scripts\python.exe viewer\server.py` (auto-opens browser to `http://127.0.0.1:8000/`). `--no-browser`, `--port`, `--host` flags. Add `flask` to requirements.txt — done. **The backend wins because:** 50k+ JPEG tiles per slide × 256 KB cluster slot on K: drive = 13 GB/slide of disk waste. Backend generates everything in memory → 0 tile files → ~14 GB saved per slide.

**Multi-run overlay comparison**: the viewer auto-discovers `predict_patches_*` directories alongside the default `predict_patches/` in each slide's `patches/` folder. Each directory becomes a toggle button in the viewer header. Primary use: comparing native-resolution vs MPP-adjusted inference on 20x slides. `main.py` auto-generates `predict_patches_mpp_adjusted/` for 20x slides after the main pipeline (use `--no-mpp` to skip). 40x slides are skipped (scale ~1.0, no comparison needed). See Step 8.8 in the guide. Key implementation details:
- `_discover_runs()` in `server.py` scans `patches/` for dirs matching `predict_patches_<suffix>`. Suffix becomes the run name.
- Named runs get their own routes: `visual_<run>.dzi` / `visual_<run>_files/` (OSD derives tile URLs from the DZI path).
- `manifest.json` includes a `runs` array: `[{name, label, dzi}, ...]`. Frontend dynamically creates one button per run. Single-run slides show "With predictions" (original UX); multi-run slides show "Default" + "MPP-adjusted (40x equiv.)".
- `cached_visual_tile()` takes `run_name` param so different runs cache independently.
- Manifest endpoint replaces `case.runs` on every request (not update — so deleted dirs disappear).
- **MPP rerun alignment**: `rerun_with_mpp.py` reads the full 512x512 level-0 area, downscales to ~256 (FOV matching), upscales back to 512 (model input), runs inference. The 512x512 mask maps 1:1 to the level-0 area — no mask rescaling. Earlier versions that read only 256px at level-0 produced misaligned overlays.
- **GPU memory caveat**: the rerun script and QuPath inference both load the model on GPU. Don't run them concurrently — the second process can crash with access violation (`0xC0000005`).

### Snapshot mode: static `viewer/build_viewer.py` (Phase 7)

Pre-generates `source.dzi` (JPEG, from openslide) + `visual.dzi` (transparent PNG, from `predict_patches/`) into the case's output directory, plus copies `viewer.html/js/css` and writes `manifest.json`. Output is fully self-contained — `python -m http.server` from the directory serves it without any backend.

Use this **only** when handing off one case to a colleague who has a browser but no Python. Key gotchas (already encoded in the script, mentioned here so future Claude doesn't reintroduce them):
- Tile filename extension must match the DZI XML `Format` — `.jpeg` for `Format="jpeg"`, `.png` for `Format="png"`. `.jpg` causes every tile to 404 → solid black viewport.
- Read visual data from `patches/predict_patches/`, NOT from `assembled/visual/` — the latter is mostly black background due to how `ImageAssembler` works.
- `viewer.js` MUST use the wrapper-object `tileSources` form with explicit `{x:0, y:0, width:1, opacity:...}` — bare strings give side-by-side layout, not overlap.

Both modes share `viewer.html`, `viewer.js`, `viewer.css`. The viewer fetches `manifest.json` relatively, which works whether served from `/` (snapshot) or `/case/<case>/<slide>/` (backend). The backend's manifest includes a `back_url` field; when present, `viewer.js` shows a "← Cohort" link in the header. The notes textarea tries `notes.json` POST first (backend), falls back to localStorage (snapshot).

### Don't revert these — earlier broken approaches we threw out

1. Building visual from `assembled/visual/` canvases — those are mostly black background (only 1–3 patches pasted per 2500×2500 cell). Read from `predict_patches/` directly.
2. Saving source tiles as `.jpg` while DZI says `Format="jpeg"` — every tile 404s.
3. Passing `tileSources: ['source.dzi', 'visual.dzi']` as bare strings — OSD lays them side-by-side, not overlapping.
4. Parallelizing across DZI levels instead of across rows within a level — leaves most workers idle on the heavy levels.
5. Pre-generating source DZI tiles to disk — kills disk via cluster overhead. Use the backend.

## Pathologist viewer — original static-only doc

`viewer/build_viewer.py` produces a self-contained OpenSeadragon viewer per pipeline output directory:

- **source.dzi** + `source_files/{level}/{col}_{row}.jpeg` — JPEG pyramid generated from the original SVS via `openslide.deepzoom.DeepZoomGenerator` (12 worker processes, sparse-aware, row-level parallelism). Sparse skip uses a 2500×2500 grid derived from `patches/predict_patches/`. **Tile extension MUST be `.jpeg` to match `Format="jpeg"` in the DZI XML — `.jpg` causes every tile to 404 and the viewport to render solid black.**
- **visual.dzi** + `visual_files/{level}/{col}_{row}.png` — RGBA PNG transparent overlay generated from `patches/predict_patches/predict_<x>_<y>.png` (per-pixel class indices). Class 0 is fully transparent; classes 1–5 use their `main.py` color at `OVERLAY_ALPHA = 140`. Lower DZI levels are 2× downsampled with LANCZOS, alpha preserved. Sparse skip is stricter than source: tiles must overlap a patch AND the patch must contain non-background pixels in the relevant region.
- **viewer.html / viewer.js / viewer.css** — copied to the top of `<output_root>` so the URL is `http://127.0.0.1:8000/viewer.html`.

The viewer uses OpenSeadragon's **multi-image overlay pattern**: both DZIs are passed to the constructor as wrapper objects with explicit `{x: 0, y: 0, width: 1, opacity: ...}` so they overlap pixel-for-pixel in OSD's world. Source is the always-visible base layer (opacity 1); visual is an additive overlay (opacity 0 by default, toggled to 1 by the "With predictions" button). **Do not pass tileSources as bare strings — OSD's default is side-by-side, not overlapping.** The `open` handler defensively re-pins the visual item's bounds to source's bounds in case OSD ignored `width: 1` for the second item.

**Earlier broken approaches we threw out** (do not revert to these):
1. Building the visual layer from `assembled/visual/` canvases — those canvases are mostly black background because `ImageAssembler` only pastes the 1–3 tissue patches per 2500×2500 cell. Read from `predict_patches/` directly instead.
2. Saving source tiles as `.jpg` while DZI says `Format="jpeg"` — every tile 404s.
3. Passing `tileSources: ['source.dzi', 'visual.dzi']` as bare strings — OSD lays them side-by-side, not overlapping.
4. Parallelizing across DZI levels instead of across rows within a level — leaves most workers idle on the heavy levels.

**Sparse tile skipping is the default and intentional.** See `HEPATOCYTE_APP_GUIDE.qmd` Phase 7 ("Step 7.2: Sparse tile skipping") for the full rationale and the override path. Do NOT change this default without reading that section first.

The build uses only packages already in `requirements.txt` (no `pyvips`, no `conda` deps). On a 20-core machine a typical biopsy slide builds in ~13 minutes and produces ~5–13 GB of source pyramid + ~5–10 MB visual pyramid per slide. Run it as `venv\Scripts\python.exe viewer\build_viewer.py <output_root>`; pass `--no-serve` for unattended batch builds, `--workers N` to change parallelism, `--source-only` / `--visual-only` to rebuild just one half. **Note:** `requirements.txt` installs CPU-only torch by default — for GPU pipeline runs, install the CUDA wheel separately (`pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126`). The viewer build itself doesn't need CUDA.

## QuPath menu (Phase 9 / Step 9.M) — **verified working in production**

`qupath/hepatocyte_menu.groovy` is the **recommended entry point** for the QuPath workflow. Install once per QuPath session via `Automate → Script editor → File → Open → Run`. It registers `Extensions → Hepatocyte` with these items:

- `1. Import slides from folder...` — folder picker → recursive `*.svs` glob → add to project → set H&E. Idempotent.
- `2. Run inference on selected annotations` — per-region inference on the open slide.
- `3. Run inference on whole project (unlabelled / tissue)` — iterates every image, finds inference candidates, runs Python once per slide, persists each via `entry.saveImageData()`. Idempotent (skips annotations that already have `Hepatocyte: total` measurement).
- `4. Auto-detect tissue (current slide)` — runs QuPath's built-in `SimpleTissueDetection2` plugin with **MPP-aware minimum area** so detected tissue is always ≥ one model patch.
- `5. Auto-detect tissue (whole project)` — same as 4. but iterates the project via `QPEx.setBatchProjectAndImage`.
- Settings... / Reset: Reset / Help: About — config dialog (path pickers + numeric fields), reset, info.

End-to-end verified on real slides: import → tissue detect → batch inference → polygons + per-class measurements + Excel reports.

**Key invariants future-Claude must NOT break**:

- **`isInferenceCandidate(ann)` filter**: returns `true` for any annotation whose PathClass is NOT one of `HEPATOCYTE_PREDICTION_CLASSES = ["Balloon dystrophy", "Mesenchymal", "Non-nuclear", "Normal", "Steatosis"]`. This is what makes whole-project inference both (a) skip the model's own predictions (avoiding recursive re-processing) and (b) include auto-detected `Tissue` annotations. Don't switch back to a `pathClass == null` check — it would exclude tissue regions.
- **`Hepatocyte: total` measurement** is the idempotency sentinel for re-runs. Don't remove it.
- **MPP-aware patch reading** in `hepatocyte_qupath_inference.py::run_roi`: detects slide MPP, computes `scale = slide_mpp / target_mpp`, reads `(patch_size / scale)`-sized regions at level 0 and upsamples to `patch_size` before feeding to the model. For 20× slides this means reading 256 and upsampling to 512. **Without this, the model produces garbage on non-40× scans.** The test that proves it: the same wand region on `ANONF23KTK15C_1_1.svs` (MPP 0.504) went from 235 polygons (94% steatosis, broken) to 1035 polygons (41% steatosis, balanced) after enabling MPP awareness.
- **MPP-aware tissue minimum area** in `effectiveTissueMinAreaMicrons(imgData)`: the floor is `max(configured, (minRoiSize * mpp)²)` so detected tissue islands always fit at least one model patch. Don't strip this — the user explicitly asked for it.
- **Per-slide param JSON** in `detectTissueWholeProject`: `tissueDetectionParamsJson(imgData)` is recomputed inside the loop because each slide may have a different MPP. Don't hoist it outside the loop.
- **Shared inference helper**: `processSlideAnnotations(imageData, annotations, slidePath)` does the actual round-trip (build request → ProcessBuilder Python → parse GeoJSON → addObjects → set measurements). Both `runInferenceFromMenu` (single slide, GUI) and `runInferenceWholeProject` (batch) call it. Don't duplicate the logic — keep the helper as the single source of truth.
- **Plain string concatenation in CONFIG**: still required (Bug #4 from Phase 9 pitfalls — see the qmd). Don't use GString templates `"${REPO}/..."` for paths.

- **Settings persist** in `<qupath_project>/config/hepatocyte_config.json` via `GsonTools` (Spider-pattern). Survives QuPath restarts; only the menu wiring needs to be reinstalled.
- **The menu duplicates the inference logic** from `hepatocyte_segment.groovy` (~150 lines) rather than importing it, because Groovy script-evaluation in QuPath's editor is fragile. **If you fix a bug in one, mirror it in the other.** The two share `qupath/hepatocyte_qupath_inference.py` (the Python side) so most fixes are Python-only and apply to both.
- The "Import slides" item folds together the `add_images_to_project.groovy` + `set_all_images_as_HE.groovy` standalone scripts into one menu action.
- **Excel report**: every successful inference run writes a multi-sheet `.xlsx` to `<project>/reports/<slide>/<timestamp>_<runId>.xlsx`. Sheets: `Summary` (matches `morphometry_report.xlsx` format exactly for downstream-tool compatibility), `Per ROI` (wide format with class counts + ratios), `Metadata` (parameters, paths, timestamp). Persistent across runs (NOT deleted by `KEEP_TEMP_FILES = false`).
- The menu is **per-session** because QuPath doesn't auto-load Groovy scripts at startup. Same limitation as kaiko-qupath, spider-qupath, GrandQC-QuPath. Making it permanent requires packaging as a `.jar` extension — separate task, not in scope.

**Reference patterns surveyed when building the menu** (read these before modifying the menu): `D:\DigitalPathologyDrafts\spider-qupath\scripts\spider_plugin_menu.groovy` (config persistence + JavaFX dialogs), `D:\DigitalPathologyDrafts\kaiko-qupath\scripts\clinical_midnight_menu.groovy` (numbered step items, audit logging), `D:\DigitalPathologyDrafts\GrandQC-QuPath\scripts\GrandQC_Menu.groovy` (settings dialog with `GridPane` + `ChoiceBox`).

## QuPath integration (Phase 9 in the guide)

`qupath/hepatocyte_qupath_inference.py` + `qupath/hepatocyte_segment.groovy` give pathologists a way to run the segmentation model on user-selected ROIs from inside QuPath, with predictions appearing back as classified annotations.

- **Workflow**: pathologist draws Rectangle/Polygon annotation in QuPath, selects it, opens `hepatocyte_segment.groovy` in `Automate → Script editor`, clicks Run. Polygons appear inside the ROI ~3 sec later (GPU).
- **Bridge**: ProcessBuilder + filesystem JSON. Same pattern as kaiko-qupath / GrandQC-QuPath / spider-qupath / PinkKidney. Groovy writes `request.json` to `%TEMP%`, calls `venv\Scripts\python.exe qupath\hepatocyte_qupath_inference.py request.json result.geojson`, parses result via `PathIO.readObjectsFromGeoJSON`, calls `addObjects` + `fireHierarchyUpdate`.
- **Python script is standalone** — does NOT import from `end2end.py` or `segmentation/pipeline.py`. Loads the same TorchScript checkpoint and uses identical preprocessing (`A.Compose([A.ToGray(p=1.0, method='weighted_average')])`) and postprocessing (argmax with the same shape-detection logic from `segmentation/pipeline.py::_postprocess_mask`) so its predictions agree with the batch pipeline pixel-for-pixel.
- **Vectorization is per-cell, not per-class-region.** `mask_to_features` imports `morphometry.CellCounter` (the same watershed pipeline used by the batch morphometry stage) and runs distance-transform → `peak_local_max` → `watershed` on each class binary mask BEFORE calling `cv2.findContours`. Output: one polygon per cell, even when same-class hepatocytes touch each other. Without this step, `cv2.findContours(RETR_EXTERNAL)` on a class binary mask emits ONE polygon per connected blob, merging every touching cell into a single highlighted region — the bug we shipped a fix for. The request's `min_area` is forwarded as `CellCounterConfig.default_min_cell_area` so one knob still controls the minimum cell size; `min_distance` stays at the batch pipeline default (15 px) which is appropriate for cells at the model's ~0.25 µm/px training scale. Coordinates are translated from ROI-local to slide level-0 before going into the GeoJSON.
- **Class metadata is duplicated** between `main.py`, `viewer/server.py`, and `qupath/hepatocyte_qupath_inference.py`. Single source of truth would couple four entry points; the duplication is intentional. If you change a class color, update all four constant blocks.
- **Slide path resolution** from QuPath's ImageServer URI is the trickiest part. The Groovy `resolveSlidePath()` tries `getURIs()` first, falls back to regex-parsing `server.getPath()`, handles `BioFormatsImageServer:file:/`, `OpenslideImageServer:file:///`, percent-encoding, Windows drive letters. Fails loudly if the URI isn't a local file (network/OMERO scheme).

**Smoke test (no QuPath required)**: `venv\Scripts\python.exe qupath\hepatocyte_qupath_inference.py qupath\test_request.json qupath\test_result.geojson`. Runs in ~5 sec on GPU, produces ~130 polygons across all 5 classes for the included tissue-rich ROI from ANON902ITK1MA. Use this when iterating on the inference code; only test the Groovy side after Python is solid. The script's `KEEP_TEMP_FILES = true` flag in the CONFIG block keeps the request/result JSON for inspection.

**Production state of the QuPath round-trip**: end-to-end verified on a wand-drawn 4705×6303 shape covering 36% of its bounding box. 564 polygons imported (71 balloon, 26 mesenchymal, 208 non-nuclear, 224 normal, 35 steatosis), per-class measurements added to the parent annotation, total runtime 16.4 sec including the openslide reads.

**Critical features that must NOT be removed without thinking**:
- **Shape clipping**: Groovy extracts `roi.getGeometry()`, serializes to WKT via `org.locationtech.jts.io.WKTWriter`, sends as `shape_wkt` field. Python parses with `shapely.wkt.loads`, rasterizes via `cv2.fillPoly` into `shape_mask`, skips patches outside the shape, and zeroes class predictions outside the shape before vectorization. Without this, wand-drawn / polygon annotations get predictions in their bounding box (including areas the user didn't draw).
- **Shapely polygon cleaning**: `_contour_to_clean_rings()` runs `cv2.approxPolyDP` → int round + dedup → `shapely.Polygon.is_valid` → `make_valid()` for self-intersecting bowties → emit one ring per valid sub-polygon. Without this, JTS's `PrecisionReducer` rejects the entire batch on the first self-intersecting polygon (`Reduction failed, possible invalid input`).
- **`min_roi_size` filter** (default = `PATCH_SIZE` = 512 in either dim): both Groovy pre-filter and Python safety net skip annotations smaller than one model patch.
- **Plain string concatenation in Groovy CONFIG**: `REPO + "/foo"`, NOT `"${REPO}/foo"`. Template literals produce `GStringImpl` instances which break `ProcessBuilder`, Gson serialization, and `MeasurementsMap.put`. The script went through 6 sequential bug fixes related to this; do not reintroduce GStrings.
- **`com.google.gson` for JSON, not `groovy.json.*`**: QuPath's bundled Groovy strips `groovy.json` from the classpath. Use `qupath.lib.io.GsonTools` + `com.google.gson.JsonParser` (the PinkKidney pattern).
- **Slashy regex literals can't contain forward slashes**: use `~"..."` Java string-pattern compiled regexes for any pattern containing `/`.

**Bug chain documented in `HEPATOCYTE_APP_GUIDE.qmd` Phase 9 → "Pitfalls"** section. 8 pitfalls total. Read that section before modifying the QuPath integration.

**Project setup scripts** (Step 9.0): `qupath/add_images_to_project.groovy` and `qupath/set_all_images_as_HE.groovy` are adapted from PinkKidney's scripts of the same names. They handle the one-time-and-recurring task of importing slides into the QuPath project at `K:\hepatocyte-app-qupath\` (project folder lives outside the repo). Both are **idempotent** — re-running after a new slide is extracted only processes the new slides. Source dir for the import is hardcoded to `K:\liver-tru-cut-medical\extractedData\` and globbed recursively for `*.svs`. The day-to-day "add a new slide" loop is documented in `qupath/PROJECT_SETUP.md` and Phase 9 Step 9.0 of the guide.

## Pipeline entry point

`main.py` is now **auto-discovery + idempotent batch**. It walks `K:\liver-tru-cut-medical\extractedData\*\*.svs`, derives output dirs as `K:\liver-tru-cut-medical\data\hepatocyte-app-pipeline-output\<case>\<slide_basename>\`, and skips slides whose `morphometry/morphometry_report.xlsx` already exists. CLI flags: `--list`, `--case <name>`, `--slide <path>`, `--force`. Errors on individual slides are caught and logged so the batch continues.

To process a new slide: extract the zip into `extracted/<case>/`, run `venv\Scripts\python.exe main.py`. No code edits needed. Documented in `HEPATOCYTE_APP_GUIDE.qmd` Phase 3.

## Project

End-to-end deep learning pipeline for liver histopathology WSI segmentation and cell morphometry. Takes a whole-slide image (PNG/TIFF/SVS), runs a TorchScript segmentation model over patches, reassembles patches into fixed-size canvases, then runs instance separation (Watershed) to count cells per class and emits an Excel report.

## Data locations

The pipeline operates on data stored outside the repo on the `K:\` drive. These paths are user/workstation-specific — do not hardcode them in committed scripts beyond `main.py` examples, and never commit the data itself.

| Path | Contents |
|------|----------|
| `K:\liver-tru-cut-medical\rawData\` | Downloaded anonymised slide archives (ZIP files containing `.svs`). Landing zone only. |
| `K:\liver-tru-cut-medical\extractedData\` | Unzipped slides. Each archive expands into its own subfolder, so `.svs` files live one level deep (e.g. `K:\liver-tru-cut-medical\extractedData\<case>\*.svs`). This is what the pipeline reads from. |
| `K:\liver-tru-cut-medical\data\` | Case-level metadata, labels, and derived tables associated with the slide set. |
| `K:\liver-tru-cut-medical\data\liver_tru_cut_medical.fmp12` | FileMaker Pro 12+ database — the source of truth for case metadata / labels that accompany the slides. Read from Python via `filemaker_io.py` (see below). |

When wiring `input_paths` in `main.py`, glob from `K:\liver-tru-cut-medical\extractedData\`, not the raw zip folder. Output roots should live on `K:\` but **not** under these input directories (to keep raw/extracted/data cleanly separated from pipeline artifacts).

### Reading the FileMaker database

`filemaker_io.py` at the repo root is the single entry point for loading `liver_tru_cut_medical.fmp12` into pandas. It supports two access paths:

- **Exported file** — `read_export(path)` loads a `.csv`/`.tsv`/`.xlsx` export of a FileMaker table. Export from FileMaker Pro (`File > Export Records...`) into `K:\liver-tru-cut-medical\data\` once, then read repeatedly from Python. Zero infrastructure; uses `pandas` + `openpyxl` which are already required.
- **Live ODBC** — `read_odbc(sql)`, `list_tables_odbc()`, `list_columns_odbc(table)`. Requires (a) FileMaker Pro running with the `.fmp12` open, (b) *File → Sharing → Enable ODBC/JDBC Access* turned on, (c) the FileMaker ODBC driver installed, and (d) `pip install pyodbc`. `pyodbc` is **not** in `requirements.txt` by design — it's imported lazily so the export path works without it. When adding ODBC code, catch the `RuntimeError` raised by `_connect()` to give users the setup instructions.

The database schema is not documented in this repo. Use `list_tables_odbc()` / `list_columns_odbc()` for live discovery, or inspect layouts in FileMaker Pro. Build domain-specific loaders (e.g. "slide filename → diagnosis") on top of `read_export`/`read_odbc` — don't duplicate connection logic.

## Environment & commands

- Python 3.10, dependencies in `requirements.txt` (torch 2.7, albumentations ~2.0, openslide-python, scikit-image, opencv-python-headless, openpyxl, etc.). A local `venv/` is already present in the repo root.
- Install: `pip install -r requirements.txt`
- Run the pipeline: `python main.py` — edit `input_paths`, `output_paths`, and `model_path` inside `main.py:37-66` before running. There is no CLI; configuration is literal source edits.
- Model weights live under `weights/` (gitignored). The default checkpoint `weights/baseline-1-jit.pth` is distributed out-of-band, not committed.
- No tests, linter, or build system are configured in this repo.

## Architecture

The top-level orchestrator is `End2EndPipeline` in `end2end.py`. Its `run()` method executes three fixed stages; understanding the data handoff between them is the key to being productive here:

1. **Patch-based segmentation** — `segmentation/pipeline.py::WSISegmentationPipeline.patched_segment()` iterates patches from an `AbstractImageIterator`, skips low-variance patches (`patch.std() < 10`, treated as non-tissue), runs batched inference on a TorchScript model, and writes three parallel patch directories under `<output_root>/patches/`: `source_patches/`, `predict_patches/`, `visual_patches/`. Patch filenames encode their `(x, y)` top-left coordinate (`src_{x}_{y}.png`, `predict_{x}_{y}.png`, `vis_{x}_{y}.png`) — the assembler relies on this naming.

2. **Canvas assembly** — `image_tools/image_assembler.py::ImageAssembler` is instantiated three separate times (once each for visual, predict, and source patches) and produces fixed-size canvases (default `tile_size=2500`) under `<output_root>/assembled/{visual,predict,source}/`. The pipeline deliberately produces multiple canvases per WSI rather than one huge image.

3. **Morphometry** — `morphometry/` separates touching cells via Watershed, assigns per-instance IDs, draws labeled overlays, and aggregates counts across all assembled canvases into `<output_root>/morphometry/morphometry_report.xlsx`. The stage iterates `source/` and `predict/` canvas lists in parallel and relies on them being in matching order. Note `end2end.py:181` calls `os.mkdir(morphometry_dir)` (not `makedirs`, no `exist_ok`), so re-running against an existing output root will fail at this step.

### Image iterator selection

`End2EndPipeline.__init__` dispatches on file extension (`end2end.py:74-89`):
- `.png` → `StandardImageIterator` (loads entire image via PIL)
- `.svs`, `.tif` → `WholeSlideImageIterator` (streams via `openslide`)
- `.tiff` is **not** currently matched despite being advertised in the README.

Both iterators live in `image_tools/image_iterators.py` and share the `AbstractImageIterator` interface (`get_dimensions`, `get_patches` yielding `(patch, (x, y))`). Add new formats by extending the dispatch and subclassing `AbstractImageIterator`.

### Model contract

`utils.py::load_model` uses `torch.jit.load` — the pipeline only supports **TorchScript** checkpoints, not plain `state_dict`s. The default device is CPU; `WSISegmentationPipeline` will auto-upgrade to CUDA if available only when `device` is passed as falsy, but `End2EndPipeline` currently hard-defaults to `device='cpu'` via the pipeline's default argument. `_postprocess_mask` (`segmentation/pipeline.py:204`) accepts model outputs in `(C,H,W)`, `(H,W,C)`, or `(H,W)` shape and argmaxes multi-channel outputs.

### Class configuration flows through construction

Class names and colors are passed as parallel structures (`List[str]` and `Dict[int, Tuple[float,float,float]]`) from `main.py` into `End2EndPipeline`, then fanned out to `PredictVisualizer` (overlay rendering), `CellCounter` (uses `{i: name for i,name in enumerate(class_names) if name != 'background'}` as the index→name map), and `InstanceVisualizer`. Index 0 must be `background`; it is filtered out of morphometry. If you change the class list, update both `class_names` and `class_colors` together and make sure the model's output channels match.

## Conventions worth preserving

- Low-variance patches are skipped silently to avoid wasting inference on empty slide regions — don't remove this filter without a replacement tissue mask.
- Patch coordinate naming (`{prefix}_{x}_{y}.png`) is an implicit contract between `WSISegmentationPipeline` and `ImageAssembler`. Changing it requires updating both.
- `End2EndPipeline` mutates `output_root` via `os.mkdir` / `os.makedirs`-less calls in several places; when adding new output stages, mirror the existing pattern and guard with `os.path.exists` checks (see `_create_folders` in `segmentation/pipeline.py:124`).
