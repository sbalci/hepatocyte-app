"""
hepatocyte_qupath_inference.py — runs the hepatocyte segmentation model on
user-selected ROIs from QuPath and writes a GeoJSON of predicted polygons.

Called by qupath/hepatocyte_segment.groovy via ProcessBuilder. Stays self-
contained (no imports from end2end.py / segmentation/pipeline.py) so it can
evolve independently of the batch pipeline. The model itself is the same
TorchScript checkpoint used by main.py (weights/baseline-1-jit.pth).

Request format (JSON file path passed as argv[1]):

    {
        "slide_path":  "K:\\liver-tru-cut-medical\\extractedData\\<case>\\<slide>.svs",
        "model_path":  "K:\\hepatocyte-app\\weights\\baseline-1-jit.pth",
        "rois": [
            { "id": "qupath-uuid-or-name",
              "x": 12345, "y": 6789,
              "w": 4096,  "h": 4096 },
            ...
        ],
        "patch_size": 512,    // optional, default 512
        "min_area":   15,     // optional, default 15 (px², for noise filter)
        "device":     "auto"  // optional: "auto" | "cuda" | "cpu"
    }

Output (FeatureCollection GeoJSON written to argv[2]):

    {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "...",
                "geometry": { "type": "Polygon", "coordinates": [[...slide pixel coords...]] },
                "properties": {
                    "objectType": "annotation",
                    "classification": { "name": "Steatosis", "color": [102, 25, 153] },
                    "parent_roi_id": "..."
                }
            },
            ...
        ]
    }

QuPath's `PathIO.readObjectsFromGeoJSON` accepts this directly.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import cv2
import openslide
import albumentations as A
from PIL import Image
from shapely import wkt as shapely_wkt
from shapely.geometry import MultiPolygon as ShapelyMultiPolygon
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.validation import make_valid

# Make the repo root importable so we can reuse morphometry/CellCounter for
# watershed-based instance separation (the same logic main.py uses for the
# batch pipeline). Without this, cv2.findContours on a class binary mask
# merges every touching same-class cell into a single polygon — which is
# the exact bug that prompted this import.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from morphometry import CellCounter, CellCounterConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Class metadata — same indices and colors as main.py:41-56.
# ---------------------------------------------------------------------------
CLASSES = [
    {"index": 0, "name": "background",        "label": "Background",        "color": [0, 0, 0]},
    {"index": 1, "name": "balloon_dystrophy", "label": "Balloon dystrophy", "color": [204, 51, 51]},
    {"index": 2, "name": "mesenchymal_cells", "label": "Mesenchymal",       "color": [76, 178, 76]},
    {"index": 3, "name": "non_nuclear",       "label": "Non-nuclear",       "color": [255, 229, 76]},
    {"index": 4, "name": "relatively_normal", "label": "Normal",            "color": [25, 127, 204]},
    {"index": 5, "name": "steatosis",         "label": "Steatosis",         "color": [102, 25, 153]},
]
CLASS_BY_INDEX = {c["index"]: c for c in CLASSES}

# Default inference parameters — match the segmentation pipeline (segmentation/pipeline.py + main.py).
DEFAULT_PATCH_SIZE = 512
DEFAULT_STRIDE = 512
DEFAULT_MIN_AREA_PX = 15
DEFAULT_TISSUE_STD = 10  # patches with std < this are skipped (treated as glass)
# An ROI smaller than this (in either dimension) cannot produce a single full
# model patch. We skip such ROIs with a clear log message rather than running
# inference on a mostly-padded input. Override with `min_roi_size` in the
# request JSON. Defaults to one patch.
DEFAULT_MIN_ROI_SIZE = DEFAULT_PATCH_SIZE
# Target MPP — the slide pixel size the model was trained on. The pipeline
# was originally built for 40× scans (MPP ~0.25 μm/px). On 20× slides
# (MPP ~0.50) features appear half-size in pixel space, which the model
# can't handle. The MPP-aware reader below detects the actual slide MPP and
# reads scaled patches that, when upsampled, present features at the
# expected pixel scale. Override with `target_mpp` in the request JSON.
DEFAULT_TARGET_MPP = 0.25

# Same preprocessing the batch pipeline applies before feeding patches to the model.
TRANSFORMS = A.Compose([A.ToGray(p=1.0, method="weighted_average")])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_model(model_path: str, device: torch.device) -> torch.jit.ScriptModule:
    """Load the TorchScript model and move to the requested device."""
    model = torch.jit.load(model_path, map_location=device)
    model.to(device)
    model.eval()
    return model


def preprocess_patch(patch: np.ndarray) -> torch.Tensor:
    """HWC uint8 RGB → CHW float32 [0, 1] (no batch dim)."""
    return torch.from_numpy(patch.transpose(2, 0, 1)).float() / 255.0


def postprocess_mask(out: np.ndarray) -> np.ndarray:
    """Convert raw model output to a (H, W) uint8 class index mask.

    Mirrors segmentation/pipeline.py::_postprocess_mask so the QuPath
    integration agrees with the batch pipeline pixel-for-pixel.
    """
    if out.ndim == 3:
        if out.shape[0] in (1, 3, 4, 5, 6) and out.shape[0] < out.shape[-1]:
            return np.argmax(out, axis=0).astype(np.uint8)
        return np.argmax(out, axis=-1).astype(np.uint8)
    if out.ndim == 2:
        return out.astype(np.uint8)
    raise ValueError(f"unexpected mask shape: {out.shape}")


# ---------------------------------------------------------------------------
# ROI inference
# ---------------------------------------------------------------------------

def rasterize_shape_to_roi_mask(
    shape: ShapelyPolygon | ShapelyMultiPolygon,
    roi_x: int,
    roi_y: int,
    roi_w: int,
    roi_h: int,
) -> np.ndarray:
    """Rasterize a shapely geometry (in slide level-0 coordinates) into a
    binary uint8 mask of shape (roi_h, roi_w) in ROI-LOCAL coordinates.

    Pixels INSIDE the shape are 1, outside are 0. Polygon holes (interior
    rings) are punched out. Used to clip the model's class predictions to
    the actual annotation shape, not just its bounding box.
    """
    mask = np.zeros((roi_h, roi_w), dtype=np.uint8)

    if shape.geom_type == "Polygon":
        polys = [shape]
    elif shape.geom_type == "MultiPolygon":
        polys = list(shape.geoms)
    elif shape.geom_type == "GeometryCollection":
        polys = [g for g in shape.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        # Flatten any nested MultiPolygons
        polys = sum(
            [[p] if p.geom_type == "Polygon" else list(p.geoms) for p in polys], [],
        )
    else:
        # LineString / Point / etc — nothing to rasterize.
        return mask

    for poly in polys:
        # Exterior ring → fill 1.
        ext = np.array(
            [[int(round(x - roi_x)), int(round(y - roi_y))] for x, y in poly.exterior.coords],
            dtype=np.int32,
        )
        if len(ext) >= 3:
            cv2.fillPoly(mask, [ext], 1)
        # Interior rings (holes) → punch back to 0.
        for interior in poly.interiors:
            hole = np.array(
                [[int(round(x - roi_x)), int(round(y - roi_y))] for x, y in interior.coords],
                dtype=np.int32,
            )
            if len(hole) >= 3:
                cv2.fillPoly(mask, [hole], 0)

    return mask


def compute_mpp_scale(slide: openslide.OpenSlide, target_mpp: float) -> float:
    """Return the read-time scale factor needed to make slide pixels match
    the model's training MPP.

    For a 40× slide (MPP ~0.25) with target_mpp=0.25 → scale = 1.0 (no change).
    For a 20× slide (MPP ~0.50) with target_mpp=0.25 → scale = 2.0 (read half-
    size patches at level 0 and upsample to model input size, so each cell
    occupies the expected number of model-input pixels).
    """
    try:
        slide_mpp = float(slide.properties.get("openslide.mpp-x", 0) or 0)
    except (TypeError, ValueError):
        slide_mpp = 0.0
    if slide_mpp <= 0 or target_mpp <= 0:
        return 1.0
    return slide_mpp / target_mpp


def run_roi(
    slide: openslide.OpenSlide,
    model: torch.jit.ScriptModule,
    device: torch.device,
    roi_x: int,
    roi_y: int,
    roi_w: int,
    roi_h: int,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = DEFAULT_STRIDE,
    tissue_std: float = DEFAULT_TISSUE_STD,
    shape_mask: np.ndarray | None = None,
    target_mpp: float = DEFAULT_TARGET_MPP,
) -> np.ndarray:
    """Run patch-based inference over an ROI and return a (roi_h, roi_w) class mask.

    MPP-aware: detects the slide's actual pixel size and reads scaled patches
    so the model always sees features at its training scale. For a 40× slide
    this is a no-op (scale=1, read 512×512, no resize). For a 20× slide
    (scale=2) the function reads 256×256 regions at level 0 and upsamples
    them to 512×512 before feeding to the model — features now appear at the
    expected pixel scale and the model produces meaningful output.

    Stride and the resulting class mask are in SLIDE-pixel coordinates so
    downstream vectorization stays in slide coordinates. The mask cell at
    (py, px) is the model's class prediction for that slide pixel.

    If `shape_mask` is provided (binary uint8, same dimensions as the ROI),
    class predictions outside the shape are zeroed out at the end. Patches
    entirely outside the shape mask are skipped to save inference cost.
    """
    mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    patches_processed = 0
    patches_skipped_glass = 0
    patches_skipped_outside = 0

    # MPP-aware patch geometry:
    #   - read_size: how many slide-level-0 pixels to read per patch
    #   - effective_stride: how many slide-level-0 pixels to advance per step
    # On a 40× slide both equal patch_size / stride. On a 20× slide they're
    # halved so the model still receives a `patch_size`-sized input that
    # represents the same physical area as a 40× patch.
    scale = compute_mpp_scale(slide, target_mpp)
    if scale <= 0:
        scale = 1.0
    read_size = max(1, int(round(patch_size / scale)))
    effective_stride = max(1, int(round(stride / scale)))
    needs_resize = read_size != patch_size
    if needs_resize:
        print(
            f"    MPP scale: slide={slide.properties.get('openslide.mpp-x', '?')} "
            f"target={target_mpp}, scale={scale:.3f} -> "
            f"read {read_size}x{read_size}, stride {effective_stride}, "
            f"resize -> {patch_size}x{patch_size}",
            flush=True,
        )

    for py in range(0, roi_h, effective_stride):
        for px in range(0, roi_w, effective_stride):
            # Patch's slide-pixel rect inside the ROI (in slide coords).
            ph_end = min(py + read_size, roi_h)
            pw_end = min(px + read_size, roi_w)

            # Skip if this patch's slide region is entirely outside the shape mask.
            if shape_mask is not None:
                if not shape_mask[py:ph_end, px:pw_end].any():
                    patches_skipped_outside += 1
                    continue

            slide_x = roi_x + px
            slide_y = roi_y + py

            patch_pil = slide.read_region((slide_x, slide_y), 0, (read_size, read_size))
            patch_pil = patch_pil.convert("RGB")
            if needs_resize:
                patch_pil = patch_pil.resize((patch_size, patch_size), Image.LANCZOS)
            patch_rgb = np.array(patch_pil)

            if patch_rgb.std() < tissue_std:
                patches_skipped_glass += 1
                continue

            transformed = TRANSFORMS(image=patch_rgb)["image"]
            tensor = preprocess_patch(transformed).unsqueeze(0).to(device)

            with torch.no_grad():
                out = model(tensor)

            out_np = out.detach().cpu().numpy()
            if out_np.ndim == 4:
                out_np = out_np[0]
            patch_mask = postprocess_mask(out_np)

            # If we resized the input up, the model output is at model-input
            # resolution (patch_size). We need to downsample it back to slide
            # pixel resolution (read_size) before placing into the ROI mask.
            if needs_resize and patch_mask.shape != (read_size, read_size):
                pm_pil = Image.fromarray(patch_mask, mode="L")
                pm_pil = pm_pil.resize((read_size, read_size), Image.NEAREST)
                patch_mask = np.asarray(pm_pil)

            ph, pw = patch_mask.shape
            place_h = min(ph, roi_h - py)
            place_w = min(pw, roi_w - px)
            mask[py:py + place_h, px:px + place_w] = patch_mask[:place_h, :place_w]
            patches_processed += 1

    # Clip predictions to the shape mask (if provided): everything outside
    # the shape goes back to class 0 (background, which we ignore in the
    # vectorization step).
    if shape_mask is not None:
        mask[shape_mask == 0] = 0

    skip_msg = f"{patches_skipped_glass} skipped (low variance)"
    if shape_mask is not None:
        skip_msg += f", {patches_skipped_outside} skipped (outside shape)"
    print(
        f"    patches: {patches_processed} processed, {skip_msg}",
        flush=True,
    )
    return mask


# ---------------------------------------------------------------------------
# Mask → GeoJSON
# ---------------------------------------------------------------------------

def _ring_from_shapely(poly: ShapelyPolygon) -> list[list[int]] | None:
    """Convert a (valid) shapely Polygon's exterior to a closed integer ring.
    Returns None if the polygon collapses to fewer than 3 distinct points
    after int-rounding (degenerate)."""
    coords = list(poly.exterior.coords)
    points: list[list[int]] = []
    last: tuple[int, int] | None = None
    for cx, cy in coords:
        x = int(round(cx))
        y = int(round(cy))
        if last is not None and last == (x, y):
            continue
        points.append([x, y])
        last = (x, y)
    if len(points) < 3:
        return None
    if points[0] != points[-1]:
        points.append(points[0])
    return points


def _contour_to_clean_rings(
    contour: np.ndarray,
    x_offset: int,
    y_offset: int,
    min_area: int,
    *,
    simplify_epsilon: float = 0.75,
) -> list[list[list[int]]]:
    """Convert one OpenCV contour into one or more JTS-valid closed integer
    rings, ready for QuPath import.

    Cleaning pipeline (each step addresses a real failure mode we hit):
      1. cv2.approxPolyDP to merge nearly-collinear points before rounding
         to int. Reduces vertex count and the risk of degenerate edges.
      2. Translate ROI-local coordinates → slide level-0 coordinates,
         cast to int, drop consecutive duplicates.
      3. Build a shapely Polygon and check `is_valid`.
      4. If valid: return a single ring.
         If invalid (typically a thin sliver that cv2 produced as a
         self-intersecting bowtie): call shapely.validation.make_valid,
         which auto-fixes by splitting at the intersection points. The
         result can be a single Polygon or a MultiPolygon — we emit one
         ring per valid sub-polygon, dropping any below `min_area`.
         If make_valid returns something exotic (LineString,
         GeometryCollection containing only lines): drop the contour.
      5. Each emitted ring goes back through int-rounding + dedupe, so the
         output is always integer-pixel and JTS-friendly.

    Returns a (possibly empty) list of closed integer rings.
    """
    if simplify_epsilon > 0:
        contour = cv2.approxPolyDP(contour, simplify_epsilon, closed=True)

    # First pass: build int-rounded points and dedupe consecutive duplicates.
    raw_points: list[tuple[int, int]] = []
    last: tuple[int, int] | None = None
    for p in contour:
        x = int(p[0][0]) + x_offset
        y = int(p[0][1]) + y_offset
        if last is not None and last == (x, y):
            continue
        raw_points.append((x, y))
        last = (x, y)
    if len(raw_points) < 3:
        return []

    # Build a shapely polygon (it auto-closes) and check validity.
    try:
        poly = ShapelyPolygon(raw_points)
    except Exception:
        return []

    if poly.is_valid and poly.area >= min_area:
        ring = _ring_from_shapely(poly)
        return [ring] if ring is not None else []

    if not poly.is_valid:
        try:
            fixed = make_valid(poly)
        except Exception:
            return []

        rings: list[list[list[int]]] = []
        # make_valid can return Polygon, MultiPolygon, GeometryCollection, etc.
        # We accept Polygon and MultiPolygon (for multi-piece bowties), and
        # extract any Polygon members from a GeometryCollection.
        candidates: list[ShapelyPolygon] = []
        if fixed.geom_type == "Polygon":
            candidates = [fixed]
        elif fixed.geom_type == "MultiPolygon":
            candidates = list(fixed.geoms)
        elif fixed.geom_type == "GeometryCollection":
            candidates = [g for g in fixed.geoms if g.geom_type == "Polygon"]
        for sub in candidates:
            if sub.area < min_area:
                continue
            ring = _ring_from_shapely(sub)
            if ring is not None:
                rings.append(ring)
        return rings

    # Valid but below min_area
    return []


def mask_to_features(
    mask: np.ndarray,
    *,
    x_offset: int,
    y_offset: int,
    min_area: int,
    parent_id: str | None = None,
    feature_id_prefix: str = "",
) -> tuple[list[dict], dict[str, int]]:
    """Vectorize a class index mask into one GeoJSON polygon PER CELL.

    Per-class watershed instance separation (same algorithm the batch
    pipeline runs in morphometry/counter.py::CellCounter.count) is applied
    BEFORE vectorization. Without this step, cv2.findContours on the class
    binary mask emits one polygon per connected region, which merges every
    touching same-class hepatocyte into a single highlighted blob — the
    exact symptom this fix addresses.

    Per non-background class:
      1. binary = (mask == class_id)
      2. morphology open/close + remove_small_objects (MaskPreprocessor)
      3. distance transform + peak_local_max → watershed markers
      4. watershed → labeled mask (one unique int label per cell)
      5. cv2.findContours on each label's binary → one contour per cell
      6. _contour_to_clean_rings → JTS-valid polygon

    Coordinates are in SLIDE pixel space (level 0): caller passes the ROI
    offset so polygons land in the right place when QuPath imports them.
    Counts reflect the polygons actually emitted (some can be dropped by
    the JTS-validity cleanup); they should match the batch pipeline's
    morphometry_report.xlsx for the same prediction mask.
    """
    features: list[dict] = []
    counts: dict[str, int] = {c["name"]: 0 for c in CLASSES if c["index"] != 0}
    dropped_invalid = 0
    split = 0

    # Watershed-based instance separation — pixel-equivalent to morphometry/.
    # default_min_cell_area reuses the request's min_area so one knob still
    # controls "how small a polygon can be"; min_distance stays at the batch
    # pipeline default (15 px) which is appropriate for cells at the model's
    # ~0.25 µm/px training scale.
    index_name_mapping = {
        c["index"]: c["name"] for c in CLASSES if c["index"] != 0
    }
    counter_config = CellCounterConfig(
        default_min_cell_area=int(min_area),
    )
    counter = CellCounter(index_name_mapping, counter_config)
    _, labeled_masks = counter.count(mask)

    for cls in CLASSES:
        idx = cls["index"]
        if idx == 0:
            continue

        labeled = labeled_masks.get(idx)
        if labeled is None or labeled.size == 0:
            continue
        max_label = int(labeled.max())
        if max_label == 0:
            continue

        for lbl in range(1, max_label + 1):
            cell_binary = (labeled == lbl).astype(np.uint8) * 255
            if not cell_binary.any():
                continue

            # CHAIN_APPROX_SIMPLE is more JTS-friendly than CHAIN_APPROX_TC89_KCOS
            # because it only emits corner points of straight edges. Final
            # validation is done by shapely in _contour_to_clean_rings.
            contours, _ = cv2.findContours(
                cell_binary,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            for c in contours:
                if cv2.contourArea(c) < min_area:
                    continue

                rings = _contour_to_clean_rings(c, x_offset, y_offset, min_area)
                if not rings:
                    dropped_invalid += 1
                    continue
                if len(rings) > 1:
                    # cv2 produced a self-intersecting contour and shapely's
                    # make_valid() split it into multiple valid sub-polygons.
                    split += 1

                for ring in rings:
                    props = {
                        "objectType": "annotation",
                        "classification": {
                            "name": cls["label"],
                            "color": cls["color"],
                        },
                    }
                    if parent_id:
                        props["parent_roi_id"] = parent_id

                    features.append({
                        "type": "Feature",
                        "id": f"{feature_id_prefix}{cls['name']}-{counts[cls['name']]}",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [ring],
                        },
                        "properties": props,
                    })
                    counts[cls["name"]] += 1

    if dropped_invalid or split:
        print(f"    polygon cleanup: dropped {dropped_invalid} degenerate, "
              f"split {split} self-intersecting", flush=True)
    return features, counts


# ---------------------------------------------------------------------------
# Excel report
# ---------------------------------------------------------------------------

def write_excel_report(
    output_path: Path,
    *,
    slide_path: str,
    model_path: str,
    counts_per_roi: dict[str, dict[str, int]],
    metadata: dict[str, object],
) -> None:
    """Write a multi-sheet Excel report similar to morphometry/morphometry_report.xlsx
    so downstream tooling can consume QuPath inference output the same way it
    consumes batch-pipeline output.

    Sheets:
      - "Summary"   : class | counts (matches morphometry_report.xlsx exactly)
      - "Per ROI"   : one row per ROI with all class counts, total, hepatocyte
                      total (normal+steatosis+balloon), and the steatosis /
                      balloon ratios used by the cohort viewer sidebar
      - "Metadata"  : key | value (slide path, model, parameters, timestamp)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Sheet 1: Summary — totals across all ROIs.
    totals: dict[str, int] = {c["name"]: 0 for c in CLASSES if c["index"] != 0}
    for roi_counts in counts_per_roi.values():
        for cls_name, n in roi_counts.items():
            if cls_name in totals:
                totals[cls_name] += int(n)
    summary_df = pd.DataFrame(
        list(totals.items()),
        columns=["class", "counts"],
    )

    # Sheet 2: Per ROI — wide format.
    class_cols = [c["name"] for c in CLASSES if c["index"] != 0]
    per_roi_rows = []
    for roi_id, counts in counts_per_roi.items():
        row: dict[str, object] = {"roi_id": roi_id}
        for cls in class_cols:
            row[cls] = int(counts.get(cls, 0))
        total = sum(row[c] for c in class_cols)
        hepato_total = (
            row["relatively_normal"]
            + row["steatosis"]
            + row["balloon_dystrophy"]
        )
        row["total"] = total
        row["hepatocyte_total"] = hepato_total
        row["steatosis_pct"] = (
            round(row["steatosis"] / hepato_total * 100, 2)
            if hepato_total else None
        )
        row["balloon_pct"] = (
            round(row["balloon_dystrophy"] / hepato_total * 100, 2)
            if hepato_total else None
        )
        per_roi_rows.append(row)
    per_roi_df = pd.DataFrame(
        per_roi_rows,
        columns=["roi_id"] + class_cols + [
            "total", "hepatocyte_total", "steatosis_pct", "balloon_pct",
        ],
    )

    # Sheet 3: Metadata — flat key/value table.
    meta_rows = [
        ("slide_path", slide_path),
        ("model_path", model_path),
        ("generated_at", time.strftime("%Y-%m-%dT%H:%M:%S")),
    ]
    for k, v in metadata.items():
        meta_rows.append((str(k), str(v)))
    meta_df = pd.DataFrame(meta_rows, columns=["key", "value"])

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        per_roi_df.to_excel(writer, sheet_name="Per ROI", index=False)
        meta_df.to_excel(writer, sheet_name="Metadata", index=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def resolve_device(spec: str) -> torch.device:
    spec = (spec or "auto").lower()
    if spec == "cuda":
        if not torch.cuda.is_available():
            print("WARNING: cuda requested but unavailable; falling back to cpu", flush=True)
            return torch.device("cpu")
        return torch.device("cuda")
    if spec == "cpu":
        return torch.device("cpu")
    # auto
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: hepatocyte_qupath_inference.py <request.json> <output.geojson>",
              file=sys.stderr)
        return 2

    request_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    if not request_path.exists():
        print(f"ERROR: request file not found: {request_path}", file=sys.stderr)
        return 2

    request = json.loads(request_path.read_text(encoding="utf-8"))
    slide_path = request["slide_path"]
    model_path = request["model_path"]
    rois = request.get("rois", [])
    patch_size = int(request.get("patch_size", DEFAULT_PATCH_SIZE))
    stride = int(request.get("stride", DEFAULT_STRIDE))
    min_area = int(request.get("min_area", DEFAULT_MIN_AREA_PX))
    tissue_std = float(request.get("tissue_std", DEFAULT_TISSUE_STD))
    min_roi_size = int(request.get("min_roi_size", patch_size))
    target_mpp = float(request.get("target_mpp", DEFAULT_TARGET_MPP))
    device_spec = request.get("device", "auto")
    # Optional Excel report path. When set, write the summary report to this
    # location after inference completes (regardless of GeoJSON success).
    output_xlsx_path = request.get("output_xlsx_path")

    if not Path(slide_path).exists():
        print(f"ERROR: slide not found: {slide_path}", file=sys.stderr)
        return 2
    if not Path(model_path).exists():
        print(f"ERROR: model not found: {model_path}", file=sys.stderr)
        return 2
    if not rois:
        print("ERROR: no rois in request", file=sys.stderr)
        return 2

    print(f"slide:        {slide_path}", flush=True)
    print(f"model:        {model_path}", flush=True)
    print(f"rois:         {len(rois)}", flush=True)
    print(f"patch_size:   {patch_size}", flush=True)
    print(f"stride:       {stride}", flush=True)
    print(f"min_area:     {min_area} px²", flush=True)
    print(f"min_roi_size: {min_roi_size} px (smaller ROIs are skipped)", flush=True)
    print(f"target_mpp:   {target_mpp} um/px (model training scale)", flush=True)

    device = resolve_device(device_spec)
    print(f"device:     {device}", flush=True)

    t0 = time.time()
    model = load_model(model_path, device)
    print(f"model loaded in {time.time() - t0:.1f}s", flush=True)

    slide = openslide.OpenSlide(slide_path)
    try:
        slide_w, slide_h = slide.level_dimensions[0]
        print(f"slide dims: {slide_w} x {slide_h} px", flush=True)

        all_features: list[dict] = []
        all_counts: dict[str, dict[str, int]] = {}

        skipped_too_small = 0
        for i, roi in enumerate(rois):
            rid = str(roi.get("id", f"roi_{i}"))
            rx = max(0, int(roi["x"]))
            ry = max(0, int(roi["y"]))
            rw = min(int(roi["w"]), slide_w - rx)
            rh = min(int(roi["h"]), slide_h - ry)
            if rw <= 0 or rh <= 0:
                print(f"  roi {rid}: degenerate after clipping ({rw}x{rh}), skipping",
                      flush=True)
                continue
            if rw < min_roi_size or rh < min_roi_size:
                print(f"  roi {rid}: too small ({rw}x{rh}, minimum is "
                      f"{min_roi_size}x{min_roi_size}), skipping",
                      flush=True)
                skipped_too_small += 1
                continue

            # Optional: parse the annotation's actual shape (Well-Known Text).
            # When present, the model output is clipped to the shape so
            # predictions only appear inside the wand-drawn / polygon region,
            # not in the rest of the bounding box.
            shape_mask: np.ndarray | None = None
            shape_note = "bbox"
            shape_wkt_str = roi.get("shape_wkt")
            if shape_wkt_str:
                try:
                    shape_geom = shapely_wkt.loads(shape_wkt_str)
                    if not shape_geom.is_valid:
                        shape_geom = make_valid(shape_geom)
                    shape_mask = rasterize_shape_to_roi_mask(
                        shape_geom, rx, ry, rw, rh,
                    )
                    coverage = float(shape_mask.sum()) / max(1, rw * rh)
                    shape_note = f"shape ({coverage * 100:.0f}% of bbox)"
                except Exception as e:
                    print(f"  roi {rid}: WARNING failed to parse shape_wkt ({e}); "
                          f"falling back to bbox-only",
                          flush=True)
                    shape_mask = None
                    shape_note = "bbox (shape_wkt parse error)"

            print(f"  roi {rid}: ({rx},{ry}) {rw}x{rh} [{shape_note}]", flush=True)

            t_roi = time.time()
            mask = run_roi(
                slide, model, device, rx, ry, rw, rh,
                patch_size=patch_size, stride=stride, tissue_std=tissue_std,
                shape_mask=shape_mask, target_mpp=target_mpp,
            )
            features, counts = mask_to_features(
                mask,
                x_offset=rx, y_offset=ry,
                min_area=min_area,
                parent_id=rid,
                feature_id_prefix=f"{rid}_",
            )
            elapsed = time.time() - t_roi
            total_polys = sum(counts.values())
            print(f"    inference + vectorize: {elapsed:.1f}s, "
                  f"{total_polys} polygon(s)", flush=True)
            for cls_name, n in counts.items():
                if n:
                    print(f"      {cls_name}: {n}", flush=True)

            all_features.extend(features)
            all_counts[rid] = counts
    finally:
        slide.close()

    geojson = {
        "type": "FeatureCollection",
        "features": all_features,
        "metadata": {
            "slide_path": slide_path,
            "model_path": model_path,
            "patch_size": patch_size,
            "min_area": min_area,
            "device": str(device),
            "counts_per_roi": all_counts,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    }
    output_path.write_text(json.dumps(geojson, indent=2), encoding="utf-8")
    total_features = len(all_features)
    print(f"\nwrote {total_features} feature(s) to {output_path}", flush=True)

    # Write the Excel analysis report if the request asked for one. Done after
    # the GeoJSON write so the user gets the data even if the QuPath import
    # later fails for some reason.
    if output_xlsx_path:
        try:
            xlsx_target = Path(output_xlsx_path)
            write_excel_report(
                xlsx_target,
                slide_path=slide_path,
                model_path=model_path,
                counts_per_roi=all_counts,
                metadata={
                    "patch_size": patch_size,
                    "stride": stride,
                    "min_area": min_area,
                    "min_roi_size": min_roi_size,
                    "tissue_std": tissue_std,
                    "target_mpp": target_mpp,
                    "device": str(device),
                    "total_polygons": total_features,
                    "rois_processed": len(all_counts),
                    "rois_skipped_too_small": skipped_too_small,
                },
            )
            print(f"wrote Excel report to {xlsx_target}", flush=True)
        except Exception as exc:
            print(f"WARNING: failed to write Excel report ({exc})", flush=True)

    print(f"total elapsed: {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
