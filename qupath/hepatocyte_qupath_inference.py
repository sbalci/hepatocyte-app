"""
hepatocyte_qupath_inference.py — runs the hepatocyte segmentation model on
user-selected ROIs from QuPath, or imports external model outputs (pipeline
patch directories, mask/probability tensors, LabelMe JSON + consensus CSV),
and writes a GeoJSON of classified cell polygons with exact manuscript
morphometrics and uncertainty metrics.

Grounded in:
  Borbat et al., "A Single-Cell Human Liver Histopathology Dataset and
  Multi-Observer Variability Study: Morphometric Drivers, Latent-Class
  Modeling, and Panel Design" (Zenodo DOI: 10.5281/zenodo.25687678).

CLI modes:
  1. Inference:
       hepatocyte_qupath_inference.py <request.json> <output.geojson>
  2. External output import:
       hepatocyte_qupath_inference.py --import-masks <import_request.json> <output.geojson>
  3. Environment & model self-test:
       hepatocyte_qupath_inference.py --selftest [model.pth]

Live inference requires valid, effectively isotropic source MPP metadata.
External imports require explicit destination-grid mpp_um. Other new fields
(`label_scheme`, `input_mode`, `entropy_threshold`, `confidence_threshold`)
are optional with sensible defaults.
"""
from __future__ import annotations

import base64
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import openslide
import pandas as pd
import torch
from PIL import Image
from shapely import wkt as shapely_wkt
from shapely.geometry import MultiPolygon as ShapelyMultiPolygon
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.validation import make_valid

# Make the repo root importable so we can reuse morphometry/CellCounter for
# watershed-based instance separation. Falls back to an inline equivalent if
# hepatocyte_qupath_inference.py is copied outside the repository.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from morphometry import CellCounter, CellCounterConfig  # noqa: E402
except ImportError:
    from dataclasses import dataclass, field
    from scipy import ndimage
    from skimage.feature import peak_local_max
    from skimage.morphology import remove_small_objects
    from skimage.segmentation import watershed

    @dataclass
    class CellCounterConfig:
        skip_class_ids: set[int] = field(default_factory=lambda: {0})
        default_min_cell_area: int = 100
        default_min_distance: int = 15
        default_morph_kernel_size: int = 3

    class CellCounter:
        def __init__(self, class_mapping: dict[int, str], config: CellCounterConfig | None = None):
            self.class_mapping = class_mapping
            self.config = config or CellCounterConfig()

        def count(self, mask: np.ndarray) -> tuple[dict[str, int], dict[int, np.ndarray]]:
            counts: dict[str, int] = {}
            labeled_masks: dict[int, np.ndarray] = {}
            ks = self.config.default_morph_kernel_size
            ks = ks if ks % 2 == 1 else ks + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
            for class_id, name in self.class_mapping.items():
                if class_id in self.config.skip_class_ids:
                    continue
                binary = (mask == class_id).astype(np.uint8)
                opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
                closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
                cleaned = remove_small_objects(
                    closed.astype(bool), min_size=self.config.default_min_cell_area
                ).astype(np.uint8)
                if cleaned.sum() == 0:
                    counts[name] = 0
                    labeled_masks[class_id] = np.zeros_like(binary, dtype=np.int32)
                    continue
                dist = ndimage.distance_transform_edt(cleaned)
                coords = peak_local_max(
                    dist,
                    min_distance=self.config.default_min_distance,
                    labels=cleaned,
                    threshold_rel=0.3,
                )
                if len(coords) == 0:
                    labeled, _ = ndimage.label(cleaned)
                    labeled = labeled.astype(np.int32)
                else:
                    markers = np.zeros(cleaned.shape, dtype=np.int32)
                    for idx, (r, c) in enumerate(coords, 1):
                        markers[r, c] = idx
                    labeled = watershed(-dist, markers, mask=cleaned).astype(np.int32)
                counts[name] = int(np.sum(np.unique(labeled) > 0))
                labeled_masks[class_id] = labeled
            return counts, labeled_masks


# ---------------------------------------------------------------------------
# Class metadata — Manuscript (default) & Legacy taxonomies
# ---------------------------------------------------------------------------
CLASSES_MANUSCRIPT: list[dict[str, Any]] = [
    {"index": 0, "name": "background",           "label": "Background",           "color": [0, 0, 0]},
    {"index": 1, "name": "ballooning",           "label": "Ballooning",           "color": [204, 51, 51]},
    {"index": 2, "name": "non_parenchymal",      "label": "Non-parenchymal",      "color": [76, 178, 76]},
    {"index": 3, "name": "anucleate_hepatocyte", "label": "Anucleate hepatocyte", "color": [255, 229, 76]},
    {"index": 4, "name": "normal_hepatocyte",    "label": "Normal hepatocyte",    "color": [25, 127, 204]},
    {"index": 5, "name": "steatosis",            "label": "Steatosis",            "color": [102, 25, 153]},
]

CLASSES_LEGACY: list[dict[str, Any]] = [
    {"index": 0, "name": "background",        "label": "Background",        "color": [0, 0, 0]},
    {"index": 1, "name": "balloon_dystrophy", "label": "Balloon dystrophy", "color": [204, 51, 51]},
    {"index": 2, "name": "mesenchymal_cells", "label": "Mesenchymal",       "color": [76, 178, 76]},
    {"index": 3, "name": "non_nuclear",       "label": "Non-nuclear",       "color": [255, 229, 76]},
    {"index": 4, "name": "relatively_normal", "label": "Normal",            "color": [25, 127, 204]},
    {"index": 5, "name": "steatosis",         "label": "Steatosis",         "color": [102, 25, 153]},
]

# Default module-level CLASSES follows the manuscript taxonomy.
CLASSES = CLASSES_MANUSCRIPT
CLASS_BY_INDEX = {c["index"]: c for c in CLASSES}
UNCERTAIN_TIE_LABEL = "Uncertain / Tie"
UNCERTAIN_TIE_COLOR = [180, 180, 180]

# Map any technical key, legacy key, display label, or label-me-qc alias -> class index 1..5
# (returns 0 for explicit tie/uncertain markers, None if unrecognized)
_CLASS_ALIAS_MAP: dict[str, int] = {
    # Class 1: Ballooning / Balloon dystrophy
    "ballooning": 1,
    "balloon_dystrophy": 1,
    "balloon dystrophy": 1,
    "ballooned": 1,
    "ballooned_hepatocyte": 1,
    "ballooned_hepatocytes": 1,
    "balloon": 1,
    # Class 2: Non-parenchymal / Mesenchymal
    "non_parenchymal": 2,
    "non-parenchymal": 2,
    "non parenchymal": 2,
    "non_parenchymal_cell": 2,
    "non_parenchymal_cells": 2,
    "mesenchymal": 2,
    "mesenchymal_cells": 2,
    "mesenchymal_cell": 2,
    "stromal": 2,
    "sinusoidal": 2,
    # Class 3: Anucleate hepatocyte / Non-nuclear
    "anucleate_hepatocyte": 3,
    "anucleate hepatocyte": 3,
    "anucleate_hepatocytes": 3,
    "anucleate": 3,
    "anucleate_profile": 3,
    "non_nuclear": 3,
    "non-nuclear": 3,
    "non nuclear": 3,
    "non_nuclei": 3,
    "non-nuclei": 3,
    "non nuclei": 3,
    # Class 4: Normal hepatocyte / Relatively normal
    "normal_hepatocyte": 4,
    "normal hepatocyte": 4,
    "normal_hepatocytes": 4,
    "normal": 4,
    "relatively_normal": 4,
    "relatively normal": 4,
    # Class 5: Steatosis
    "steatosis": 5,
    "steatotic": 5,
    "steatotic_hepatocyte": 5,
    "steatotic_hepatocytes": 5,
    # Ties / uncertain (mapped to sentinel -1 by canonicalize_class_name)
    "tie": -1,
    "exact_tie": -1,
    "uncertain": -1,
    "uncertain / tie": -1,
    "uncertain_tie": -1,
    "unclassifiable": -1,
    "ambiguous": -1,
}

# Default inference parameters
DEFAULT_PATCH_SIZE = 512
DEFAULT_STRIDE = 512
DEFAULT_MIN_AREA_PX = 15
DEFAULT_TISSUE_STD = 10
DEFAULT_MIN_ROI_SIZE = DEFAULT_PATCH_SIZE
DEFAULT_TARGET_MPP = 0.25
# One scalar drives both axes; tolerate only numerical metadata rounding.
MPP_REL_TOL = 1e-6
DEFAULT_LABEL_SCHEME = "manuscript"
DEFAULT_INPUT_MODE = "grayscale"
DEFAULT_ENTROPY_THRESHOLD = 1.0
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
ENLARGED_AREA_NORM_THRESHOLD = 1.5

# Max cells written directly to Excel "Per Cell" sheet before spilling to sibling CSV
MAX_EXCEL_CELL_ROWS = 100_000

# Preprocessing transforms & ImageNet constants
GRAYSCALE_TRANSFORM = A.Compose([A.ToGray(p=1.0, method="weighted_average")])
TRANSFORMS = GRAYSCALE_TRANSFORM  # backward-compatible alias
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# Manuscript canonical citation metadata
MANUSCRIPT_CITATION = (
    "Borbat A. et al., A Single-Cell Human Liver Histopathology Dataset and "
    "Multi-Observer Variability Study (Zenodo DOI: 10.5281/zenodo.25687678)"
)
BALLOONING_CAUTION = (
    "Ballooning exhibits low native inter-observer reliability (Fleiss' kappa = 0.027; "
    "0.171 among the 4 most concordant raters) and a 9.3-fold prevalence spread across "
    "aggregation rules (1.4%-13.1%). Verify ballooning and high-entropy cells visually."
)


def get_classes(label_scheme: str = DEFAULT_LABEL_SCHEME) -> list[dict[str, Any]]:
    """Return class metadata list for the requested taxonomy ('manuscript' or 'legacy')."""
    if (label_scheme or "").strip().lower() == "legacy":
        return CLASSES_LEGACY
    return CLASSES_MANUSCRIPT


def canonicalize_class_name(raw: str | None) -> int | None:
    """Map a raw class name/alias to index 1..5, -1 for tie/uncertain, or None if unknown."""
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s or s in ("nan", "none", "null", "background"):
        return None
    if s in _CLASS_ALIAS_MAP:
        return _CLASS_ALIAS_MAP[s]
    normalized = re.sub(r"[\s\-/]+", "_", s).strip("_")
    if normalized in _CLASS_ALIAS_MAP:
        return _CLASS_ALIAS_MAP[normalized]
    if "tie" in s or "uncertain" in s:
        return -1
    return None


def _rgb_palette_for_classes(classes: list[dict[str, Any]]) -> np.ndarray:
    """Return (6, 3) float32 array of RGB colors indexed 0..5 for nearest-color decoding."""
    palette = np.zeros((6, 3), dtype=np.float32)
    for c in classes:
        palette[int(c["index"])] = np.array(c["color"], dtype=np.float32)
    return palette


def rgb_mask_to_class_indices(
    rgb: np.ndarray,
    classes: list[dict[str, Any]] | None = None,
    max_color_dist: float = 120.0,
) -> np.ndarray:
    """Decode an RGB visual/assembled prediction image to uint8 class indices (0..5)."""
    cls_list = classes or CLASSES_MANUSCRIPT
    palette = _rgb_palette_for_classes(cls_list)  # (6, 3)
    h, w, _ = rgb.shape
    pixels = rgb.reshape(-1, 3).astype(np.float32)
    # Fast check: near-black pixels are always background (0)
    is_black = np.max(pixels, axis=1) < 25.0
    out = np.zeros(pixels.shape[0], dtype=np.uint8)
    non_black = ~is_black
    if np.any(non_black):
        fg_pixels = pixels[non_black]
        # Compute squared distance to foreground colors 1..5
        diffs = fg_pixels[:, None, :] - palette[None, 1:, :]
        dists_sq = np.sum(diffs * diffs, axis=2)
        nearest_fg = np.argmin(dists_sq, axis=1)
        nearest_dist = np.sqrt(dists_sq[np.arange(len(fg_pixels)), nearest_fg])
        assigned = np.where(nearest_dist <= max_color_dist, nearest_fg + 1, 0).astype(np.uint8)
        out[non_black] = assigned
    return out.reshape(h, w)


# ---------------------------------------------------------------------------
# Model & Probability Helpers
# ---------------------------------------------------------------------------

def load_model(model_path: str, device: torch.device) -> torch.jit.ScriptModule:
    """Load the TorchScript model and move to the requested device."""
    model = torch.jit.load(model_path, map_location=device)
    model.to(device)
    model.eval()
    return model


def preprocess_patch(patch_rgb: np.ndarray, input_mode: str = DEFAULT_INPUT_MODE) -> torch.Tensor:
    """Preprocess an HWC uint8 RGB patch into a CHW float32 tensor.

    Supported modes:
      - 'grayscale'    : weighted grayscale 3-channel in [0, 1] (baseline-1-jit.pth)
      - 'rgb'          : RGB in [0, 1]
      - 'rgb_imagenet' : RGB in [0, 1] standardized with ImageNet mean/std
    """
    mode = (input_mode or DEFAULT_INPUT_MODE).strip().lower()
    if mode == "grayscale":
        arr = GRAYSCALE_TRANSFORM(image=patch_rgb)["image"]
        chw = arr.transpose(2, 0, 1).astype(np.float32) / 255.0
    elif mode == "rgb":
        chw = patch_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    elif mode == "rgb_imagenet":
        chw = patch_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        chw = (chw - IMAGENET_MEAN) / IMAGENET_STD
    else:
        raise ValueError(
            f"Unsupported input_mode='{input_mode}'. "
            "Expected one of: 'grayscale', 'rgb', 'rgb_imagenet'."
        )
    return torch.from_numpy(chw)


def _to_chw_tensor(out: np.ndarray) -> np.ndarray | None:
    """Normalize a 3D model output to (C, H, W) float32 when C in (5, 6), else None."""
    if out.ndim != 3:
        return None
    if out.shape[0] in (5, 6) and out.shape[0] < out.shape[-1]:
        return out.astype(np.float32, copy=False)
    if out.shape[-1] in (5, 6) and out.shape[-1] < out.shape[0]:
        return np.transpose(out, (2, 0, 1)).astype(np.float32, copy=False)
    return None


def extract_class_probs(out: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Extract foreground class probabilities (5, H, W) float32 and hard mask (H, W) uint8.

    Auto-detects logits vs probabilities:
      - If values lie outside [0, 1] or channel sums deviate from 1.0, applies
        numerically stable softmax over the class axis.
      - For 6-channel outputs (class 0 = background), returns argmax over all 6
        channels as the mask and foreground channels [1:6] as the probabilities.
      - For 5-channel outputs (foreground only), returns argmax + 1 as the mask
        and all 5 channels as the probabilities.
      - For 2D integer masks, returns (None, mask).
    """
    if out.ndim == 2:
        return None, out.astype(np.uint8)

    chw = _to_chw_tensor(out)
    if chw is None:
        return None, postprocess_mask(out)

    # Check finite values
    if not np.all(np.isfinite(chw)):
        chw = np.nan_to_num(chw, nan=0.0, posinf=20.0, neginf=-20.0)

    c_min = float(chw.min())
    c_max = float(chw.max())
    c_sum_mean = float(chw.sum(axis=0).mean())
    needs_softmax = (c_min < -1e-4) or (c_max > 1.0001) or (abs(c_sum_mean - 1.0) > 0.05)

    if needs_softmax:
        shifted = chw - np.max(chw, axis=0, keepdims=True)
        exps = np.exp(shifted)
        denom = np.sum(exps, axis=0, keepdims=True)
        probs = exps / np.maximum(denom, 1e-12)
    else:
        denom = np.sum(chw, axis=0, keepdims=True)
        probs = chw / np.maximum(denom, 1e-12)

    if probs.shape[0] == 6:
        mask = np.argmax(probs, axis=0).astype(np.uint8)
        fg_probs = probs[1:6].astype(np.float32, copy=False)
    else:  # 5 foreground classes
        mask = (np.argmax(probs, axis=0) + 1).astype(np.uint8)
        fg_probs = probs.astype(np.float32, copy=False)

    return fg_probs, mask


def postprocess_mask(out: np.ndarray) -> np.ndarray:
    """Convert raw model output to a (H, W) uint8 class index mask."""
    if out.ndim == 3:
        if out.shape[0] in (1, 3, 4, 5, 6) and out.shape[0] < out.shape[-1]:
            return np.argmax(out, axis=0).astype(np.uint8)
        return np.argmax(out, axis=-1).astype(np.uint8)
    if out.ndim == 2:
        return out.astype(np.uint8)
    raise ValueError(f"unexpected mask shape: {out.shape}")


def compute_prob_downsample(roi_w: int, roi_h: int, max_pixels: int = 16_000_000) -> int:
    """Keep the 5-channel uint8 probability map <= ~80 MB even for huge ROIs."""
    area = max(1, roi_w) * max(1, roi_h)
    if area <= max_pixels:
        return 1
    return max(1, int(math.ceil(math.sqrt(area / float(max_pixels)))))


# ---------------------------------------------------------------------------
# Exact Manuscript Morphometrics (Section 2.7)
# ---------------------------------------------------------------------------

def _polygon_elongation_green(coords: list[list[float]] | list[tuple[float, float]]) -> float:
    """Principal-axis elongation sqrt(lambda_1 / lambda_2) from the exact 2x2
    second central area-moment inertia tensor via Green's theorem.

    Invariant to uneven vertex spacing along polygon boundaries.
    """
    if len(coords) < 3:
        return 1.0

    # Ensure open list without duplicating closing point
    pts = [(float(p[0]), float(p[1])) for p in coords]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    n = len(pts)
    if n < 3:
        return 1.0

    # Compute signed area and centroid via shoelace / Green's theorem
    twice_area = 0.0
    cx_acc = 0.0
    cy_acc = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        twice_area += cross
        cx_acc += (x0 + x1) * cross
        cy_acc += (y0 + y1) * cross

    if abs(twice_area) < 1e-12:
        return 1.0

    cx = cx_acc / (3.0 * twice_area)
    cy = cy_acc / (3.0 * twice_area)
    sign = 1.0 if twice_area > 0 else -1.0

    # Translate to centroid and enforce positive orientation via `sign`
    ixx_acc = 0.0
    iyy_acc = 0.0
    ixy_acc = 0.0
    for i in range(n):
        u0 = pts[i][0] - cx
        v0 = pts[i][1] - cy
        u1 = pts[(i + 1) % n][0] - cx
        v1 = pts[(i + 1) % n][1] - cy
        cross = (u0 * v1 - u1 * v0) * sign
        # Integral of v^2 dA -> Ixx (second moment about x-axis), u^2 dA -> Iyy
        iyy_acc += (u0 * u0 + u0 * u1 + u1 * u1) * cross
        ixx_acc += (v0 * v0 + v0 * v1 + v1 * v1) * cross
        ixy_acc += (u0 * v1 + 2.0 * u0 * v0 + 2.0 * u1 * v1 + u1 * v0) * cross

    ixx = ixx_acc / 12.0
    iyy = iyy_acc / 12.0
    ixy = ixy_acc / 24.0

    # Eigenvalues of symmetric 2x2 moment tensor
    trace_half = 0.5 * (ixx + iyy)
    diff_half = 0.5 * (ixx - iyy)
    disc = math.sqrt(max(0.0, diff_half * diff_half + ixy * ixy))
    lam1 = trace_half + disc
    lam2 = trace_half - disc
    if lam1 <= 0.0 or lam2 <= 1e-12:
        return 1.0
    ratio = math.sqrt(max(1.0, lam1 / lam2))
    return float(ratio)


def _compute_cell_morphometrics(
    ring: list[list[float]] | list[list[int]],
    mpp_um: float,
) -> dict[str, float]:
    """Compute calibrated area (um^2), perimeter (um), circularity, elongation, and centroid."""
    eff_mpp = require_positive_mpp(mpp_um, "destination mpp_um")
    try:
        poly = ShapelyPolygon(ring)
        area_px = float(poly.area)
        perim_px = float(poly.length)
        cent = poly.centroid
        cx, cy = float(cent.x), float(cent.y)
    except Exception:
        area_px = 0.0
        perim_px = 0.0
        cx = float(ring[0][0]) if ring else 0.0
        cy = float(ring[0][1]) if ring else 0.0

    area_um2 = area_px * (eff_mpp * eff_mpp)
    perim_um = perim_px * eff_mpp
    if perim_px > 1e-9:
        circularity = (4.0 * math.pi * area_px) / (perim_px * perim_px)
        circularity = max(0.0, min(1.0, circularity))
    else:
        circularity = 0.0
    elongation = _polygon_elongation_green(ring)

    return {
        "area_um2": round(area_um2, 3),
        "perimeter_um": round(perim_um, 3),
        "circularity": round(circularity, 4),
        "elongation": round(elongation, 4),
        "centroid_x": round(cx, 2),
        "centroid_y": round(cy, 2),
    }


def _compute_entropy_bits(probs: np.ndarray) -> float:
    """Shannon entropy H = -sum(p_c * log2(p_c)) in bits."""
    p = probs[probs > 1e-12]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))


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
    """Rasterize a shapely geometry (slide level-0 coords) into (roi_h, roi_w) uint8 mask."""
    mask = np.zeros((roi_h, roi_w), dtype=np.uint8)

    if shape.geom_type == "Polygon":
        polys = [shape]
    elif shape.geom_type == "MultiPolygon":
        polys = list(shape.geoms)
    elif shape.geom_type == "GeometryCollection":
        polys = [g for g in shape.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        polys = sum(
            [[p] if p.geom_type == "Polygon" else list(p.geoms) for p in polys], [],
        )
    else:
        return mask

    for poly in polys:
        ext = np.array(
            [[int(round(x - roi_x)), int(round(y - roi_y))] for x, y in poly.exterior.coords],
            dtype=np.int32,
        )
        if len(ext) >= 3:
            cv2.fillPoly(mask, [ext], 1)
        for interior in poly.interiors:
            hole = np.array(
                [[int(round(x - roi_x)), int(round(y - roi_y))] for x, y in interior.coords],
                dtype=np.int32,
            )
            if len(hole) >= 3:
                cv2.fillPoly(mask, [hole], 0)

    return mask


class CalibrationError(ValueError):
    """Physical measurement or model sampling cannot be calibrated safely."""


def require_positive_mpp(value: Any, label: str) -> float:
    """Accept a finite, strictly positive numeric calibration, never a default."""
    try:
        if isinstance(value, bool):
            raise ValueError("boolean")
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise CalibrationError(f"{label} must be a finite positive number; got {value!r}") from None
    if not math.isfinite(number) or number <= 0:
        raise CalibrationError(f"{label} must be a finite positive number; got {value!r}")
    return number


def get_slide_mpp_xy(slide: openslide.OpenSlide) -> tuple[float, float]:
    """Read measured level-0 spacing in both axes; reject unsupported anisotropy."""
    x = require_positive_mpp(slide.properties.get("openslide.mpp-x"), "OpenSlide mpp-x")
    y = require_positive_mpp(slide.properties.get("openslide.mpp-y"), "OpenSlide mpp-y")
    if not math.isclose(x, y, rel_tol=MPP_REL_TOL, abs_tol=0.0):
        raise CalibrationError(
            f"Unequal source MPP: X={x} and Y={y} um/px. "
            "This bridge uses square source pixels; anisotropic resampling and "
            "morphometry are not supported. Verify calibration before continuing."
        )
    return x, y


def get_slide_mpp(slide: openslide.OpenSlide) -> float:
    """Return a common scalar only after both source axes are validated."""
    x, y = get_slide_mpp_xy(slide)
    return x + (y - x) / 2.0


def compute_mpp_scale(slide: openslide.OpenSlide, target_mpp: float) -> float:
    """Use the same verified slide spacing for inference and morphometry."""
    target = require_positive_mpp(target_mpp, "model target_mpp")
    return get_slide_mpp(slide) / target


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
    input_mode: str = DEFAULT_INPUT_MODE,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Run patch-based inference over an ROI and return (mask, prob_u8, prob_ds).

    prob_u8 has shape (5, ceil(roi_h/prob_ds), ceil(roi_w/prob_ds)) quantized to 0..255
    for foreground classes 1..5, keeping memory bounded even on large tissue ROIs.
    """
    mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    prob_ds = compute_prob_downsample(roi_w, roi_h)
    prob_h = (roi_h + prob_ds - 1) // prob_ds
    prob_w = (roi_w + prob_ds - 1) // prob_ds
    prob_u8: np.ndarray | None = np.zeros((5, prob_h, prob_w), dtype=np.uint8)
    has_any_probs = False

    patches_processed = 0
    patches_skipped_glass = 0
    patches_skipped_outside = 0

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
            ph_end = min(py + read_size, roi_h)
            pw_end = min(px + read_size, roi_w)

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

            tensor = preprocess_patch(patch_rgb, input_mode=input_mode).unsqueeze(0).to(device)

            with torch.no_grad():
                out = model(tensor)

            out_np = out.detach().cpu().numpy()
            if out_np.ndim == 4:
                out_np = out_np[0]
            fg_probs, patch_mask = extract_class_probs(out_np)

            if needs_resize and patch_mask.shape != (read_size, read_size):
                pm_pil = Image.fromarray(patch_mask, mode="L")
                pm_pil = pm_pil.resize((read_size, read_size), Image.NEAREST)
                patch_mask = np.asarray(pm_pil)

            ph, pw = patch_mask.shape
            place_h = min(ph, roi_h - py)
            place_w = min(pw, roi_w - px)
            mask[py:py + place_h, px:px + place_w] = patch_mask[:place_h, :place_w]

            if fg_probs is not None and prob_u8 is not None:
                has_any_probs = True
                # Crop to patch bounds corresponding to slide pixels [py:py+place_h, px:px+place_w]
                if fg_probs.shape[1:] != (read_size, read_size):
                    resized_p = np.empty((5, read_size, read_size), dtype=np.float32)
                    for ch in range(5):
                        resized_p[ch] = cv2.resize(
                            fg_probs[ch], (read_size, read_size), interpolation=cv2.INTER_LINEAR
                        )
                    fg_probs = resized_p
                sub = fg_probs[:, :place_h, :place_w]
                if prob_ds > 1:
                    # Place into downsampled probability grid aligned to roi origin
                    sy0 = py // prob_ds
                    sx0 = px // prob_ds
                    sy1 = min(prob_h, (py + place_h + prob_ds - 1) // prob_ds)
                    sx1 = min(prob_w, (px + place_w + prob_ds - 1) // prob_ds)
                    th = max(1, sy1 - sy0)
                    tw = max(1, sx1 - sx0)
                    for ch in range(5):
                        ds_ch = cv2.resize(sub[ch], (tw, th), interpolation=cv2.INTER_AREA)
                        prob_u8[ch, sy0:sy0 + th, sx0:sx0 + tw] = np.clip(
                            np.rint(ds_ch * 255.0), 0, 255
                        ).astype(np.uint8)
                else:
                    prob_u8[:, py:py + place_h, px:px + place_w] = np.clip(
                        np.rint(sub * 255.0), 0, 255
                    ).astype(np.uint8)

            patches_processed += 1

    if shape_mask is not None:
        mask[shape_mask == 0] = 0

    skip_msg = f"{patches_skipped_glass} skipped (low variance)"
    if shape_mask is not None:
        skip_msg += f", {patches_skipped_outside} skipped (outside shape)"
    print(f"    patches: {patches_processed} processed, {skip_msg}", flush=True)

    return mask, (prob_u8 if has_any_probs else None), prob_ds


# ---------------------------------------------------------------------------
# Mask -> GeoJSON
# ---------------------------------------------------------------------------

def _ring_from_shapely(poly: ShapelyPolygon) -> list[list[int]] | None:
    """Convert a (valid) shapely Polygon's exterior to a closed integer ring."""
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


def _ring_from_shapely_float(poly: ShapelyPolygon, decimals: int = 2) -> list[list[float]] | None:
    """Convert a valid shapely Polygon's exterior to a closed float ring."""
    coords = list(poly.exterior.coords)
    points: list[list[float]] = []
    last: tuple[float, float] | None = None
    for cx, cy in coords:
        x = round(float(cx), decimals)
        y = round(float(cy), decimals)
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
    """Convert one OpenCV contour into one or more JTS-valid closed integer rings."""
    if simplify_epsilon > 0:
        contour = cv2.approxPolyDP(contour, simplify_epsilon, closed=True)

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

    return []


def _summarize_roi_features(
    features: list[dict[str, Any]],
    counts: dict[str, int],
    classes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute ROI-level summary including 4-class consolidation, morphometrics, and uncertainty."""
    cls_by_idx = {int(c["index"]): c for c in classes}
    normal_key = cls_by_idx[4]["name"]
    anuc_key = cls_by_idx[3]["name"]
    steat_key = cls_by_idx[5]["name"]
    ball_key = cls_by_idx[1]["name"]
    nonpar_key = cls_by_idx[2]["name"]
    normal_lbl = cls_by_idx[4]["label"]

    n_normal = int(counts.get(normal_key, 0))
    n_anuc = int(counts.get(anuc_key, 0))
    n_steat = int(counts.get(steat_key, 0))
    n_ball = int(counts.get(ball_key, 0))
    n_nonpar = int(counts.get(nonpar_key, 0))
    total = int(sum(counts.values()))

    normal_compartment = n_normal + n_anuc
    nucleated_hep_total = n_normal + n_steat + n_ball
    parenchymal_total = n_normal + n_anuc + n_steat + n_ball

    areas: list[float] = []
    confs: list[float] = []
    entropies: list[float] = []
    uncertain_cells = 0

    for feat in features:
        m = feat.get("properties", {}).get("measurements", {})
        a = m.get("Area (µm²)")
        if a is not None and math.isfinite(a) and a > 0:
            areas.append(float(a))

    median_area = float(np.median(areas)) if areas else 0.0
    if len(areas) >= 4:
        q75, q25 = np.percentile(areas, [75, 25])
        iqr_area = float(q75 - q25)
    else:
        iqr_area = 0.0

    enlarged_normal = 0
    for feat in features:
        props = feat.get("properties", {})
        m = props.get("measurements", {})
        a = m.get("Area (µm²)")
        if median_area > 0 and a is not None and math.isfinite(a):
            area_norm = float(a) / median_area
            m["Area (ROI-norm)"] = round(area_norm, 4)
            cls_name = props.get("classification", {}).get("name", "")
            if cls_name == normal_lbl and area_norm >= ENLARGED_AREA_NORM_THRESHOLD:
                enlarged_normal += 1
        c_val = m.get("Confidence")
        e_val = m.get("Entropy (bits)")
        u_val = m.get("Uncertain")
        if c_val is not None and math.isfinite(c_val):
            confs.append(float(c_val))
        if e_val is not None and math.isfinite(e_val):
            entropies.append(float(e_val))
        if u_val is not None and float(u_val) >= 0.5:
            uncertain_cells += 1

    has_probs = len(confs) > 0
    return {
        "total": total,
        "counts": {k: int(v) for k, v in counts.items()},
        "normal_compartment": normal_compartment,
        "nucleated_hepatocyte_total": nucleated_hep_total,
        "parenchymal_total": parenchymal_total,
        "steatosis_pct_nucleated": round(n_steat / nucleated_hep_total * 100.0, 2) if nucleated_hep_total else 0.0,
        "ballooning_pct_nucleated": round(n_ball / nucleated_hep_total * 100.0, 2) if nucleated_hep_total else 0.0,
        "steatosis_pct_parenchymal": round(n_steat / parenchymal_total * 100.0, 2) if parenchymal_total else 0.0,
        "ballooning_pct_parenchymal": round(n_ball / parenchymal_total * 100.0, 2) if parenchymal_total else 0.0,
        "median_cell_area_um2": round(median_area, 2),
        "iqr_cell_area_um2": round(iqr_area, 2),
        "enlarged_normal_cells": enlarged_normal,
        "mean_confidence": round(float(np.mean(confs)), 4) if has_probs else None,
        "mean_entropy_bits": round(float(np.mean(entropies)), 4) if has_probs else None,
        "uncertain_cells": uncertain_cells if has_probs else 0,
        "uncertain_pct": round(uncertain_cells / total * 100.0, 2) if (has_probs and total > 0) else 0.0,
    }


def mask_to_features(
    mask: np.ndarray,
    *,
    x_offset: int,
    y_offset: int,
    min_area: int,
    parent_id: str | None = None,
    feature_id_prefix: str = "",
    mpp_um: float,
    prob_u8: np.ndarray | None = None,
    prob_ds: int = 1,
    classes: list[dict[str, Any]] | None = None,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    scale_factor: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
    """Vectorize a class index mask into one GeoJSON polygon PER CELL with exact
    manuscript morphometrics and optional soft-label uncertainty measurements.
    """
    eff_mpp = require_positive_mpp(mpp_um, "destination mpp_um")
    sf = require_positive_mpp(scale_factor, "mask-to-destination scale_factor")
    cls_list = classes or CLASSES_MANUSCRIPT
    features: list[dict[str, Any]] = []
    counts: dict[str, int] = {c["name"]: 0 for c in cls_list if c["index"] != 0}
    dropped_invalid = 0
    split = 0

    index_name_mapping = {c["index"]: c["name"] for c in cls_list if c["index"] != 0}
    counter_config = CellCounterConfig(default_min_cell_area=int(min_area))
    counter = CellCounter(index_name_mapping, counter_config)
    _, labeled_masks = counter.count(mask)

    inv_ds = max(1, int(prob_ds))

    for cls in cls_list:
        idx = int(cls["index"])
        if idx == 0:
            continue

        labeled = labeled_masks.get(idx)
        if labeled is None or labeled.size == 0:
            continue
        max_label = int(labeled.max())
        if max_label == 0:
            continue

        for lbl in range(1, max_label + 1):
            ys, xs = np.where(labeled == lbl)
            if ys.size == 0:
                continue

            # Crop to tight bounding box for fast contour extraction
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            cell_binary = ((labeled[y0:y1, x0:x1] == lbl).astype(np.uint8)) * 255

            # Extract cell-level probability vector if prob_u8 is available
            cell_probs: np.ndarray | None = None
            if prob_u8 is not None:
                py_idx = np.clip(ys // inv_ds, 0, prob_u8.shape[1] - 1)
                px_idx = np.clip(xs // inv_ds, 0, prob_u8.shape[2] - 1)
                raw_p = prob_u8[:, py_idx, px_idx].mean(axis=1).astype(np.float64)
                p_sum = float(raw_p.sum())
                if p_sum > 1e-9:
                    cell_probs = raw_p / p_sum

            contours, _ = cv2.findContours(
                cell_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
            )

            for c in contours:
                if cv2.contourArea(c) < min_area:
                    continue

                rings = _contour_to_clean_rings(c, x0, y0, min_area)
                if not rings:
                    dropped_invalid += 1
                    continue
                if len(rings) > 1:
                    split += 1

                for local_ring in rings:
                    # Transform ROI-local mask coords to slide level-0 coords
                    if abs(sf - 1.0) > 1e-9:
                        ring = [
                            [round(x_offset + pt[0] * sf, 2), round(y_offset + pt[1] * sf, 2)]
                            for pt in local_ring
                        ]
                    else:
                        ring = [[int(x_offset + pt[0]), int(y_offset + pt[1])] for pt in local_ring]

                    morph = _compute_cell_morphometrics(ring, eff_mpp)
                    measurements: dict[str, float] = {
                        "Area (µm²)": morph["area_um2"],
                        "Perimeter (µm)": morph["perimeter_um"],
                        "Circularity": morph["circularity"],
                        "Elongation": morph["elongation"],
                    }
                    if cell_probs is not None:
                        for c_meta in cls_list:
                            c_i = int(c_meta["index"])
                            if c_i == 0:
                                continue
                            measurements[f"Prob: {c_meta['label']}"] = round(float(cell_probs[c_i - 1]), 4)
                        p_sorted = np.sort(cell_probs)
                        conf = float(p_sorted[-1])
                        margin = float(p_sorted[-1] - p_sorted[-2]) if p_sorted.size >= 2 else conf
                        ent = _compute_entropy_bits(cell_probs)
                        is_unc = 1.0 if (ent >= entropy_threshold or conf < confidence_threshold) else 0.0
                        measurements["Confidence"] = round(conf, 4)
                        measurements["Margin"] = round(margin, 4)
                        measurements["Entropy (bits)"] = round(ent, 4)
                        measurements["Uncertain"] = is_unc

                    props: dict[str, Any] = {
                        "objectType": "annotation",
                        "classification": {
                            "name": cls["label"],
                            "color": cls["color"],
                        },
                        "measurements": measurements,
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
        print(
            f"    polygon cleanup: dropped {dropped_invalid} degenerate, "
            f"split {split} self-intersecting",
            flush=True,
        )

    roi_summary = _summarize_roi_features(features, counts, cls_list)
    return features, counts, roi_summary


# ---------------------------------------------------------------------------
# Excel report (4 sheets: Summary, Per ROI, Per Cell, Metadata)
# ---------------------------------------------------------------------------

def write_excel_report(
    output_path: Path,
    *,
    slide_path: str,
    model_path: str,
    counts_per_roi: dict[str, dict[str, int]],
    summaries_per_roi: dict[str, dict[str, Any]] | None = None,
    features: list[dict[str, Any]] | None = None,
    classes: list[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write a 4-sheet Excel report grounded in the manuscript metrics."""
    cls_list = classes or CLASSES_MANUSCRIPT
    cls_by_idx = {int(c["index"]): c for c in cls_list}
    fg_classes = [c for c in cls_list if int(c["index"]) != 0]
    class_cols = [c["name"] for c in fg_classes]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata or {})

    # Sheet 1: Summary — 5-class totals + % + 4-class consolidated rows
    totals: dict[str, int] = {k: 0 for k in class_cols}
    for roi_counts in counts_per_roi.values():
        for cls_name, n in roi_counts.items():
            if cls_name in totals:
                totals[cls_name] += int(n)
    grand_total = sum(totals.values())
    n_normal = totals.get(cls_by_idx[4]["name"], 0)
    n_anuc = totals.get(cls_by_idx[3]["name"], 0)
    n_steat = totals.get(cls_by_idx[5]["name"], 0)
    n_ball = totals.get(cls_by_idx[1]["name"], 0)
    normal_comp = n_normal + n_anuc
    parenchymal = normal_comp + n_steat + n_ball

    summary_rows = []
    for c_name in class_cols:
        cnt = totals[c_name]
        pct = round(cnt / grand_total * 100.0, 2) if grand_total else 0.0
        summary_rows.append({"class": c_name, "counts": cnt, "pct_of_total": pct})
    summary_rows.append({
        "class": "[4-class] Normal compartment (normal + anucleate)",
        "counts": normal_comp,
        "pct_of_total": round(normal_comp / grand_total * 100.0, 2) if grand_total else 0.0,
    })
    summary_rows.append({
        "class": "[4-class] Parenchymal total",
        "counts": parenchymal,
        "pct_of_total": round(parenchymal / grand_total * 100.0, 2) if grand_total else 0.0,
    })
    summary_df = pd.DataFrame(summary_rows, columns=["class", "counts", "pct_of_total"])

    # Sheet 2: Per ROI
    summaries = summaries_per_roi or {}
    per_roi_rows = []
    for roi_id, counts in counts_per_roi.items():
        s = summaries.get(roi_id, {})
        row: dict[str, Any] = {"roi_id": roi_id}
        for cls_name in class_cols:
            row[cls_name] = int(counts.get(cls_name, 0))
        rn = row.get(cls_by_idx[4]["name"], 0)
        ra = row.get(cls_by_idx[3]["name"], 0)
        rs = row.get(cls_by_idx[5]["name"], 0)
        rb = row.get(cls_by_idx[1]["name"], 0)
        tot = sum(row[c] for c in class_cols)
        nuc_tot = rn + rs + rb
        par_tot = rn + ra + rs + rb
        row["total"] = tot
        row["nucleated_hepatocyte_total"] = nuc_tot
        row["parenchymal_total"] = par_tot
        row["normal_compartment_4class"] = rn + ra
        row["steatosis_pct"] = s.get("steatosis_pct_nucleated", round(rs / nuc_tot * 100.0, 2) if nuc_tot else None)
        row["balloon_pct"] = s.get("ballooning_pct_nucleated", round(rb / nuc_tot * 100.0, 2) if nuc_tot else None)
        row["steatosis_pct_parenchymal"] = s.get("steatosis_pct_parenchymal", round(rs / par_tot * 100.0, 2) if par_tot else None)
        row["ballooning_pct_parenchymal"] = s.get("ballooning_pct_parenchymal", round(rb / par_tot * 100.0, 2) if par_tot else None)
        row["median_area_um2"] = s.get("median_cell_area_um2")
        row["enlarged_normal_cells"] = s.get("enlarged_normal_cells")
        row["mean_confidence"] = s.get("mean_confidence")
        row["mean_entropy_bits"] = s.get("mean_entropy_bits")
        row["uncertain_cells"] = s.get("uncertain_cells")
        row["uncertain_pct"] = s.get("uncertain_pct")
        per_roi_rows.append(row)
    per_roi_cols = ["roi_id"] + class_cols + [
        "total", "nucleated_hepatocyte_total", "parenchymal_total", "normal_compartment_4class",
        "steatosis_pct", "balloon_pct", "steatosis_pct_parenchymal", "ballooning_pct_parenchymal",
        "median_area_um2", "enlarged_normal_cells", "mean_confidence", "mean_entropy_bits",
        "uncertain_cells", "uncertain_pct",
    ]
    per_roi_df = pd.DataFrame(per_roi_rows, columns=per_roi_cols)

    # Sheet 3: Per Cell (spill to sibling CSV if > MAX_EXCEL_CELL_ROWS)
    cell_rows: list[dict[str, Any]] = []
    prob_cols = [f"prob_{c['name']}" for c in fg_classes]
    for feat in (features or []):
        props = feat.get("properties", {})
        m = props.get("measurements", {})
        coords = feat.get("geometry", {}).get("coordinates", [[]])[0]
        if coords:
            xs = [float(p[0]) for p in coords]
            ys = [float(p[1]) for p in coords]
            cx = round(sum(xs) / len(xs), 2)
            cy = round(sum(ys) / len(ys), 2)
        else:
            cx, cy = None, None
        crow: dict[str, Any] = {
            "cell_id": feat.get("id", ""),
            "roi_id": props.get("parent_roi_id", ""),
            "class": props.get("classification", {}).get("name", ""),
            "centroid_x": cx,
            "centroid_y": cy,
            "area_um2": m.get("Area (µm²)"),
            "area_norm": m.get("Area (ROI-norm)"),
            "circularity": m.get("Circularity"),
            "elongation": m.get("Elongation"),
            "confidence": m.get("Confidence"),
            "margin": m.get("Margin"),
            "entropy_bits": m.get("Entropy (bits)"),
            "uncertain": m.get("Uncertain"),
        }
        for c_meta in fg_classes:
            crow[f"prob_{c_meta['name']}"] = m.get(f"Prob: {c_meta['label']}")
        cell_rows.append(crow)
    per_cell_cols = [
        "cell_id", "roi_id", "class", "centroid_x", "centroid_y",
        "area_um2", "area_norm", "circularity", "elongation",
        "confidence", "margin", "entropy_bits", "uncertain",
    ] + prob_cols
    per_cell_df = pd.DataFrame(cell_rows, columns=per_cell_cols)

    spilled_csv: Path | None = None
    if len(per_cell_df) > MAX_EXCEL_CELL_ROWS:
        spilled_csv = output_path.with_name(f"{output_path.stem}_cells.csv")
        per_cell_df.to_csv(spilled_csv, index=False, encoding="utf-8")
        meta["per_cell_csv"] = str(spilled_csv)
        per_cell_sheet_df = pd.DataFrame(
            [{"note": f"{len(per_cell_df)} rows exceeded Excel threshold ({MAX_EXCEL_CELL_ROWS}); exported to {spilled_csv}"}]
        )
    else:
        per_cell_sheet_df = per_cell_df

    # Sheet 4: Metadata
    meta_rows = [
        ("slide_path", slide_path),
        ("model_path", model_path),
        ("generated_at", time.strftime("%Y-%m-%dT%H:%M:%S")),
        ("manuscript_reference", MANUSCRIPT_CITATION),
        ("ballooning_reproducibility_note", BALLOONING_CAUTION),
    ]
    for k, v in meta.items():
        meta_rows.append((str(k), str(v)))
    meta_df = pd.DataFrame(meta_rows, columns=["key", "value"])

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        per_roi_df.to_excel(writer, sheet_name="Per ROI", index=False)
        per_cell_sheet_df.to_excel(writer, sheet_name="Per Cell", index=False)
        meta_df.to_excel(writer, sheet_name="Metadata", index=False)


# ---------------------------------------------------------------------------
# External Output Importers (--import-masks)
# ---------------------------------------------------------------------------

_PATCH_COORD_RE = re.compile(r"^[a-zA-Z]+_(\d+)_(\d+)\.(png|tif|tiff|jpg|jpeg)$", re.IGNORECASE)
_ASSEMBLED_RE = re.compile(r"^assembled_predict_(\d+)_(\d+)\.(png|tif|tiff|jpg|jpeg)$", re.IGNORECASE)


def _load_mask_array_and_probs(
    source_path: Path,
    classes: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load a mask or soft-probability tensor from .npy/.npz/.png/.tif/.tiff."""
    ext = source_path.suffix.lower()
    if ext == ".npy":
        arr = np.load(str(source_path))
    elif ext == ".npz":
        z = np.load(str(source_path))
        key = z.files[0]
        for k in ("probs", "probabilities", "logits", "mask", "pred", "prediction"):
            if k in z.files:
                key = k
                break
        arr = z[key]
    elif ext in (".png", ".tif", ".tiff", ".bmp"):
        im = Image.open(str(source_path))
        arr = np.array(im)
    else:
        raise ValueError(f"Unsupported mask file format: {source_path.suffix}")

    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.ndim == 3 and (arr.shape[0] in (5, 6) or arr.shape[-1] in (5, 6)):
        # Could be RGB/RGBA image if 3 channels, never hits here; 5/6 channels are logits/probs
        fg_probs, mask = extract_class_probs(arr)
        prob_u8 = None
        if fg_probs is not None:
            prob_u8 = np.clip(np.rint(fg_probs * 255.0), 0, 255).astype(np.uint8)
        return mask, prob_u8

    if arr.ndim == 3 and arr.shape[-1] >= 3:
        rgb = arr[:, :, :3]
        # If all 3 channels identical and max <= 5, treat as class-index mask
        if rgb.max() <= 5 and np.array_equal(rgb[:, :, 0], rgb[:, :, 1]):
            return rgb[:, :, 0].astype(np.uint8), None
        print("    RGB mask detected — mapping colors to nearest canonical class", flush=True)
        return rgb_mask_to_class_indices(rgb, classes=classes), None

    if arr.ndim == 2:
        return arr.astype(np.uint8), None

    raise ValueError(f"Unsupported mask array shape {arr.shape} in {source_path}")


def _find_pipeline_patch_dir(source_path: Path, run_subdir: str | None = None) -> tuple[Path, str]:
    """Locate the best prediction patch directory inside a hepatocyte-app output folder.

    Returns (patch_dir, kind) where kind is 'patches' or 'assembled'.
    """
    if run_subdir:
        for cand in (
            source_path / "patches" / run_subdir,
            source_path / run_subdir,
            source_path / "assembled" / run_subdir,
        ):
            if cand.is_dir():
                kind = "assembled" if "assembled" in cand.parts else "patches"
                return cand, kind

    # Direct patch folder passed in
    direct_files = [p.name for p in source_path.iterdir() if p.is_file()]
    if any(_PATCH_COORD_RE.match(n) for n in direct_files):
        return source_path, "patches"
    if any(_ASSEMBLED_RE.match(n) for n in direct_files):
        return source_path, "assembled"

    # Slide output dir: prefer MPP-adjusted patches, then native patches, then assembled
    for rel, kind in (
        (Path("patches") / "predict_patches_mpp_adjusted", "patches"),
        (Path("patches") / "predict_patches", "patches"),
        (Path("assembled") / "predict", "assembled"),
    ):
        cand = source_path / rel
        if cand.is_dir():
            return cand, kind

    raise FileNotFoundError(
        f"Could not find prediction patches under {source_path}. "
        "Expected patches/predict_patches*, assembled/predict, or a direct patch folder."
    )


def _import_pipeline_dir(req: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Import predictions from a hepatocyte-app pipeline output directory."""
    mpp_um = require_positive_mpp(req.get("mpp_um"), "destination mpp_um")
    source_path = Path(req["source_path"])
    run_subdir = req.get("run_subdir")
    patch_dir, kind = _find_pipeline_patch_dir(source_path, run_subdir)
    classes = get_classes(req.get("label_scheme", DEFAULT_LABEL_SCHEME))
    min_area = int(req.get("min_area", DEFAULT_MIN_AREA_PX))
    rois = req.get("rois") or []
    print(f"pipeline import: {patch_dir} (kind={kind})", flush=True)

    if kind == "assembled":
        print(
            "WARNING: Importing from assembled/predict/ (JPEG images). "
            "Prefer lossless patches/predict_patches/ when available.",
            flush=True,
        )
        tile_entries: list[tuple[int, int, int, int, Path]] = []
        # Detect tile size from first image
        assembled_files = sorted(patch_dir.iterdir())
        tile_sz = 2500
        for p in assembled_files:
            m = _ASSEMBLED_RE.match(p.name)
            if m:
                with Image.open(str(p)) as im:
                    tile_sz = im.size[0]
                break
        for p in assembled_files:
            m = _ASSEMBLED_RE.match(p.name)
            if not m:
                continue
            r_idx, c_idx = int(m.group(1)), int(m.group(2))
            tile_entries.append((c_idx * tile_sz, r_idx * tile_sz, tile_sz, tile_sz, p))
        patch_entries = tile_entries
    else:
        patch_entries = []
        for p in sorted(patch_dir.iterdir()):
            m = _PATCH_COORD_RE.match(p.name)
            if not m:
                continue
            px, py = int(m.group(1)), int(m.group(2))
            patch_entries.append((px, py, 0, 0, p))

    if not patch_entries:
        raise FileNotFoundError(f"No prediction files found in {patch_dir}")

    # Determine patch dimensions lazily
    if patch_entries[0][2] == 0:
        with Image.open(str(patch_entries[0][4])) as im:
            pw0, ph0 = im.size
        patch_entries = [(x, y, pw0, ph0, p) for (x, y, _, _, p) in patch_entries]

    all_features: list[dict[str, Any]] = []
    all_counts: dict[str, dict[str, int]] = {}
    all_summaries: dict[str, dict[str, Any]] = {}

    if rois:
        # Stitch only patches overlapping each requested ROI
        for i, roi in enumerate(rois):
            rid = str(roi.get("id", f"roi_{i}"))
            rx = int(roi["x"])
            ry = int(roi["y"])
            rw = int(roi["w"])
            rh = int(roi["h"])
            mask = np.zeros((rh, rw), dtype=np.uint8)
            used = 0
            for px, py, pw, ph, ppath in patch_entries:
                if px + pw <= rx or px >= rx + rw or py + ph <= ry or py >= ry + rh:
                    continue
                with Image.open(str(ppath)) as im:
                    arr = np.array(im)
                if arr.ndim == 3:
                    arr = rgb_mask_to_class_indices(arr[:, :, :3], classes=classes)
                else:
                    arr = arr.astype(np.uint8)
                src_x0 = max(0, rx - px)
                src_y0 = max(0, ry - py)
                dst_x0 = max(0, px - rx)
                dst_y0 = max(0, py - ry)
                copy_w = min(arr.shape[1] - src_x0, rw - dst_x0)
                copy_h = min(arr.shape[0] - src_y0, rh - dst_y0)
                if copy_w > 0 and copy_h > 0:
                    mask[dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = arr[
                        src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w
                    ]
                    used += 1

            shape_wkt_str = roi.get("shape_wkt")
            if shape_wkt_str:
                try:
                    shape_geom = shapely_wkt.loads(shape_wkt_str)
                    if not shape_geom.is_valid:
                        shape_geom = make_valid(shape_geom)
                    smask = rasterize_shape_to_roi_mask(shape_geom, rx, ry, rw, rh)
                    mask[smask == 0] = 0
                except Exception as exc:
                    print(f"  roi {rid}: WARNING shape_wkt ignored ({exc})", flush=True)

            print(f"  roi {rid}: ({rx},{ry}) {rw}x{rh}, stitched {used} patch(es)", flush=True)
            feats, counts, summary = mask_to_features(
                mask,
                x_offset=rx, y_offset=ry, min_area=min_area,
                parent_id=rid, feature_id_prefix=f"{rid}_",
                mpp_um=mpp_um, classes=classes,
            )
            all_features.extend(feats)
            all_counts[rid] = counts
            all_summaries[rid] = summary
    else:
        # Full-slide import: process patch-by-patch (or chunked by non-empty 2048px blocks)
        # to avoid allocating a gigapixel canvas in RAM.
        block_size = 2048
        blocks: dict[tuple[int, int], list[tuple[int, int, int, int, Path]]] = {}
        for entry in patch_entries:
            px, py, pw, ph, ppath = entry
            bx = (px // block_size) * block_size
            by = (py // block_size) * block_size
            # Place into all overlapping blocks (for patches spanning block borders)
            bx_end = ((px + pw - 1) // block_size) * block_size
            by_end = ((py + ph - 1) // block_size) * block_size
            for gy in range(by, by_end + 1, block_size):
                for gx in range(bx, bx_end + 1, block_size):
                    blocks.setdefault((gx, gy), []).append(entry)

        total_counts: dict[str, int] = {c["name"]: 0 for c in classes if c["index"] != 0}
        non_empty_blocks = 0
        for (bx, by), b_entries in sorted(blocks.items()):
            bmask = np.zeros((block_size, block_size), dtype=np.uint8)
            has_fg = False
            for px, py, pw, ph, ppath in b_entries:
                with Image.open(str(ppath)) as im:
                    arr = np.array(im)
                if arr.max() == 0:
                    continue
                if arr.ndim == 3:
                    arr = rgb_mask_to_class_indices(arr[:, :, :3], classes=classes)
                else:
                    arr = arr.astype(np.uint8)
                if arr.max() == 0:
                    continue
                src_x0 = max(0, bx - px)
                src_y0 = max(0, by - py)
                dst_x0 = max(0, px - bx)
                dst_y0 = max(0, py - by)
                cw = min(arr.shape[1] - src_x0, block_size - dst_x0)
                ch = min(arr.shape[0] - src_y0, block_size - dst_y0)
                if cw > 0 and ch > 0:
                    patch_slice = arr[src_y0:src_y0 + ch, src_x0:src_x0 + cw]
                    bmask[dst_y0:dst_y0 + ch, dst_x0:dst_x0 + cw] = patch_slice
                    if patch_slice.max() > 0:
                        has_fg = True
            if not has_fg:
                continue
            non_empty_blocks += 1
            feats, counts, _ = mask_to_features(
                bmask,
                x_offset=bx, y_offset=by, min_area=min_area,
                parent_id=source_path.name,
                feature_id_prefix=f"b{bx}_{by}_",
                mpp_um=mpp_um, classes=classes,
            )
            all_features.extend(feats)
            for k, v in counts.items():
                total_counts[k] = total_counts.get(k, 0) + int(v)

        rid = source_path.name
        all_counts[rid] = total_counts
        all_summaries[rid] = _summarize_roi_features(all_features, total_counts, classes)
        print(f"  processed {non_empty_blocks} non-empty block(s), {len(all_features)} polygon(s)", flush=True)

    meta = {
        "import_mode": "pipeline_dir",
        "source_path": str(source_path),
        "patch_dir": str(patch_dir),
        "kind": kind,
        "mpp_um": mpp_um,
        "calibration_source": "caller-provided destination-grid mpp_um",
        "label_scheme": req.get("label_scheme", DEFAULT_LABEL_SCHEME),
    }
    return all_features, all_counts, all_summaries, meta


def _import_mask_file(req: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Import a standalone mask or soft-probability tensor (.png/.tif/.tiff/.npy/.npz)."""
    source_path = Path(req["source_path"])
    classes = get_classes(req.get("label_scheme", DEFAULT_LABEL_SCHEME))
    min_area = int(req.get("min_area", DEFAULT_MIN_AREA_PX))
    mpp_um = require_positive_mpp(req.get("mpp_um"), "destination mpp_um")
    offset_x = int(req.get("offset_x", 0))
    offset_y = int(req.get("offset_y", 0))
    scale_factor = require_positive_mpp(req.get("scale_factor", 1.0), "mask-to-destination scale_factor")
    entropy_threshold = float(req.get("entropy_threshold", DEFAULT_ENTROPY_THRESHOLD))
    confidence_threshold = float(req.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
    parent_id = str(req.get("parent_id", source_path.stem))

    print(f"mask import: {source_path}", flush=True)
    mask, prob_u8 = _load_mask_array_and_probs(source_path, classes=classes)
    print(
        f"  shape={mask.shape}, unique={np.unique(mask).tolist()}, "
        f"soft_probs={'yes' if prob_u8 is not None else 'no'}",
        flush=True,
    )

    feats, counts, summary = mask_to_features(
        mask,
        x_offset=offset_x, y_offset=offset_y,
        min_area=min_area,
        parent_id=parent_id,
        feature_id_prefix=f"{parent_id}_",
        mpp_um=mpp_um,
        prob_u8=prob_u8,
        prob_ds=1,
        classes=classes,
        entropy_threshold=entropy_threshold,
        confidence_threshold=confidence_threshold,
        scale_factor=scale_factor,
    )
    meta = {
        "import_mode": "mask_file",
        "source_path": str(source_path),
        "offset_x": offset_x,
        "offset_y": offset_y,
        "scale_factor": scale_factor,
        "mpp_um": mpp_um,
        "calibration_source": "caller-provided destination-grid mpp_um",
        "has_soft_probabilities": prob_u8 is not None,
        "label_scheme": req.get("label_scheme", DEFAULT_LABEL_SCHEME),
    }
    return feats, {parent_id: counts}, {parent_id: summary}, meta


def _import_labelme_json(req: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Import LabelMe JSON polygons + optional Zenodo validation_consensus.csv."""
    source_path = Path(req["source_path"])
    classes = get_classes(req.get("label_scheme", DEFAULT_LABEL_SCHEME))
    cls_by_idx = {int(c["index"]): c for c in classes}
    mpp_um = require_positive_mpp(req.get("mpp_um"), "destination mpp_um")
    offset_x = float(req.get("offset_x", 0.0))
    offset_y = float(req.get("offset_y", 0.0))
    scale_factor = require_positive_mpp(req.get("scale_factor", 1.0), "mask-to-destination scale_factor")
    consensus_layer = str(req.get("consensus_layer", "labelme") or "labelme").strip()
    extract_image_path = req.get("extract_image_path")
    parent_id = str(req.get("parent_id", source_path.stem))

    data = json.loads(source_path.read_text(encoding="utf-8"))

    # Optional: extract embedded base64 imageData to PNG/JPEG
    extracted_img: str | None = None
    if extract_image_path and data.get("imageData"):
        out_img = Path(extract_image_path)
        out_img.parent.mkdir(parents=True, exist_ok=True)
        raw_b64 = data["imageData"]
        if "," in raw_b64 and raw_b64.startswith("data:"):
            raw_b64 = raw_b64.split(",", 1)[1]
        out_img.write_bytes(base64.b64decode(raw_b64))
        extracted_img = str(out_img)
        print(f"  extracted embedded imageData -> {out_img}", flush=True)

    # Optional: load validation_consensus.csv
    consensus_csv_path: Path | None = None
    if req.get("consensus_csv"):
        cp = Path(req["consensus_csv"])
        if cp.is_file():
            consensus_csv_path = cp
    else:
        for cand in (
            source_path.parent / "validation_consensus.csv",
            source_path.parent.parent / "validation_consensus.csv",
        ):
            if cand.is_file():
                consensus_csv_path = cand
                break

    consensus_rows: dict[int, dict[str, Any]] = {}
    if consensus_csv_path is not None:
        print(f"  loading consensus CSV: {consensus_csv_path}", flush=True)
        cdf = pd.read_csv(consensus_csv_path)
        # Filter rows matching this JSON filename/stem
        stem = source_path.stem
        fname = source_path.name
        subset = None
        for col in ("source_file", "file_id", "filename", "roi_id"):
            if col in cdf.columns:
                vals = cdf[col].astype(str)
                m = (vals == fname) | (vals == stem)
                if m.any():
                    subset = cdf[m].reset_index(drop=True)
                    break
        if subset is None and "object_id" in cdf.columns:
            m = cdf["object_id"].astype(str).str.startswith(f"{stem}_")
            if m.any():
                subset = cdf[m].reset_index(drop=True)
        if subset is not None:
            for idx_row, row in subset.iterrows():
                consensus_rows[idx_row] = row.to_dict()
            print(f"  matched {len(consensus_rows)} consensus rows for {fname}", flush=True)

    shapes = data.get("shapes", [])
    features: list[dict[str, Any]] = []
    counts: dict[str, int] = {c["name"]: 0 for c in classes if c["index"] != 0}
    tie_count = 0

    for i, shape in enumerate(shapes):
        raw_pts = shape.get("points", [])
        if len(raw_pts) < 3:
            continue
        transformed = [
            (offset_x + float(p[0]) * scale_factor, offset_y + float(p[1]) * scale_factor)
            for p in raw_pts
        ]
        try:
            poly = ShapelyPolygon(transformed)
            if not poly.is_valid:
                poly = make_valid(poly)
                if poly.geom_type == "MultiPolygon":
                    poly = max(poly.geoms, key=lambda g: g.area)
                elif poly.geom_type == "GeometryCollection":
                    polys = [g for g in poly.geoms if g.geom_type == "Polygon"]
                    if not polys:
                        continue
                    poly = max(polys, key=lambda g: g.area)
            ring = _ring_from_shapely_float(poly, decimals=2)
        except Exception:
            continue
        if ring is None:
            continue

        crow = consensus_rows.get(i, {})
        raw_label = shape.get("label", "")
        if consensus_layer != "labelme" and crow:
            if consensus_layer in crow and pd.notna(crow[consensus_layer]):
                raw_label = str(crow[consensus_layer])

        cls_idx = canonicalize_class_name(raw_label)
        if cls_idx is not None and 1 <= cls_idx <= 5:
            c_meta = cls_by_idx[cls_idx]
            cls_label = c_meta["label"]
            cls_color = c_meta["color"]
            counts[c_meta["name"]] += 1
        elif cls_idx == -1:
            cls_label = UNCERTAIN_TIE_LABEL
            cls_color = UNCERTAIN_TIE_COLOR
            tie_count += 1
        else:
            cls_label = str(raw_label or UNCERTAIN_TIE_LABEL)
            cls_color = UNCERTAIN_TIE_COLOR
            tie_count += 1

        morph = _compute_cell_morphometrics(ring, mpp_um)
        measurements: dict[str, float] = {
            "Area (µm²)": morph["area_um2"],
            "Perimeter (µm)": morph["perimeter_um"],
            "Circularity": morph["circularity"],
            "Elongation": morph["elongation"],
        }

        # Attach consensus uncertainty & Dawid-Skene posteriors when present
        if crow:
            for src_col, dst_key in (
                ("P_i", "Pairwise Agreement (P_i)"),
                ("pairwise_agreement", "Pairwise Agreement (P_i)"),
                ("H_i", "Vote Entropy H_i (bits)"),
                ("entropy_bits", "Vote Entropy H_i (bits)"),
                ("entropy", "Vote Entropy H_i (bits)"),
                ("ds_max_posterior", "Confidence"),
                ("ds_confidence", "Confidence"),
                ("consensus_confidence", "Confidence"),
            ):
                if src_col in crow and pd.notna(crow[src_col]):
                    try:
                        val = float(crow[src_col])
                        measurements[dst_key] = round(val, 4)
                    except (TypeError, ValueError):
                        pass
            # Copy any Dawid-Skene posterior columns
            for k, v in crow.items():
                if not pd.notna(v):
                    continue
                kl = str(k).lower()
                if kl.startswith("ds_p_") or kl.startswith("ds_prob_") or kl.startswith("vote_p_") or kl.startswith("prob_"):
                    suffix = re.sub(r"^(ds_p_|ds_prob_|vote_p_|prob_)", "", kl)
                    mapped = canonicalize_class_name(suffix)
                    if mapped is not None and 1 <= mapped <= 5:
                        lbl = cls_by_idx[mapped]["label"]
                        try:
                            measurements[f"Prob: {lbl}"] = round(float(v), 4)
                        except (TypeError, ValueError):
                            pass

        props: dict[str, Any] = {
            "objectType": "annotation",
            "classification": {"name": cls_label, "color": cls_color},
            "measurements": measurements,
            "parent_roi_id": parent_id,
        }
        features.append({
            "type": "Feature",
            "id": str(crow.get("object_id", f"{parent_id}_{i:04d}")),
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props,
        })

    if tie_count:
        counts["uncertain_tie"] = tie_count

    summary = _summarize_roi_features(features, counts, classes)
    meta = {
        "import_mode": "labelme_json",
        "source_path": str(source_path),
        "consensus_csv": str(consensus_csv_path) if consensus_csv_path else "",
        "consensus_layer": consensus_layer,
        "extracted_image": extracted_img or "",
        "mpp_um": mpp_um,
        "calibration_source": "caller-provided destination-grid mpp_um",
        "label_scheme": req.get("label_scheme", DEFAULT_LABEL_SCHEME),
    }
    print(f"  parsed {len(features)} polygon(s) from {source_path.name}", flush=True)
    return features, {parent_id: counts}, {parent_id: summary}, meta


def run_import_outputs(request_path: Path, output_path: Path) -> int:
    """Handle --import-masks <import_request.json> <output.geojson>."""
    if not request_path.exists():
        print(f"ERROR: import request file not found: {request_path}", file=sys.stderr)
        return 2

    req = json.loads(request_path.read_text(encoding="utf-8"))
    mode = str(req.get("mode", "")).strip().lower()
    classes = get_classes(req.get("label_scheme", DEFAULT_LABEL_SCHEME))
    output_xlsx_path = req.get("output_xlsx_path")

    t0 = time.time()
    try:
        if mode == "pipeline_dir":
            all_features, all_counts, all_summaries, meta = _import_pipeline_dir(req)
        elif mode == "mask_file":
            all_features, all_counts, all_summaries, meta = _import_mask_file(req)
        elif mode == "labelme_json":
            all_features, all_counts, all_summaries, meta = _import_labelme_json(req)
        else:
            print(
                f"ERROR: unknown import mode '{mode}'. Expected 'pipeline_dir', 'mask_file', or 'labelme_json'.",
                file=sys.stderr,
            )
            return 2
    except CalibrationError as exc:
        print(f"ERROR: calibration: {exc}", file=sys.stderr)
        return 2

    geojson = {
        "type": "FeatureCollection",
        "features": all_features,
        "metadata": {
            **meta,
            "counts_per_roi": all_counts,
            "summary_per_roi": all_summaries,
            "manuscript_reference": MANUSCRIPT_CITATION,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(geojson, indent=2), encoding="utf-8")
    print(f"wrote {len(all_features)} feature(s) to {output_path}", flush=True)

    if output_xlsx_path:
        try:
            xlsx_target = Path(output_xlsx_path)
            write_excel_report(
                xlsx_target,
                slide_path=str(req.get("slide_path", req.get("source_path", ""))),
                model_path=f"external:{mode}",
                counts_per_roi=all_counts,
                summaries_per_roi=all_summaries,
                features=all_features,
                classes=classes,
                metadata={**meta, "total_polygons": len(all_features)},
            )
            print(f"wrote Excel report to {xlsx_target}", flush=True)
        except Exception as exc:
            print(f"WARNING: failed to write Excel report ({exc})", flush=True)

    print(f"total import elapsed: {time.time() - t0:.1f}s", flush=True)
    return 0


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
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] in ("--selftest", "-t"):
        print(f"Python:       {sys.executable} ({sys.version.split()[0]})", flush=True)
        print(f"PyTorch:      {torch.__version__} (CUDA available: {torch.cuda.is_available()})", flush=True)
        if torch.cuda.is_available():
            print(f"GPU:          {torch.cuda.get_device_name(0)}", flush=True)
        print(f"OpenSlide:    {openslide.__version__}", flush=True)
        print("deps OK", flush=True)
        model_arg = sys.argv[2] if len(sys.argv) >= 3 else ""
        if model_arg and Path(model_arg).is_file():
            m = load_model(model_arg, torch.device("cpu"))
            del m
            print(f"Model loaded: {model_arg}", flush=True)
        else:
            print("model UNSET or not found (dependencies verified only)", flush=True)
        print("SELFTEST OK", flush=True)
        return 0

    if len(sys.argv) == 4 and sys.argv[1] == "--import-masks":
        return run_import_outputs(Path(sys.argv[2]), Path(sys.argv[3]))

    if len(sys.argv) != 3:
        print(
            "usage: hepatocyte_qupath_inference.py <request.json> <output.geojson>\n"
            "       hepatocyte_qupath_inference.py --import-masks <import_request.json> <output.geojson>\n"
            "       hepatocyte_qupath_inference.py --selftest [model.pth]",
            file=sys.stderr,
        )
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
    try:
        target_mpp = require_positive_mpp(request.get("target_mpp", DEFAULT_TARGET_MPP), "model target_mpp")
    except CalibrationError as exc:
        print(f"ERROR: calibration: {exc}", file=sys.stderr)
        return 2
    device_spec = request.get("device", "auto")
    label_scheme = str(request.get("label_scheme", DEFAULT_LABEL_SCHEME))
    input_mode = str(request.get("input_mode", DEFAULT_INPUT_MODE))
    entropy_threshold = float(request.get("entropy_threshold", DEFAULT_ENTROPY_THRESHOLD))
    confidence_threshold = float(request.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
    output_xlsx_path = request.get("output_xlsx_path")

    classes = get_classes(label_scheme)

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
    print(f"label_scheme: {label_scheme}", flush=True)
    print(f"input_mode:   {input_mode}", flush=True)
    print(f"uncertainty:  entropy >= {entropy_threshold:.2f} bits OR conf < {confidence_threshold:.2f}", flush=True)

    device = resolve_device(device_spec)
    print(f"device:       {device}", flush=True)

    t0 = time.time()
    slide = openslide.OpenSlide(slide_path)
    try:
        slide_w, slide_h = slide.level_dimensions[0]
        slide_mpp_x, slide_mpp_y = get_slide_mpp_xy(slide)
        slide_mpp = get_slide_mpp(slide)
        print(f"slide dims:   {slide_w} x {slide_h} px "
              f"(OpenSlide level-0 MPP X={slide_mpp_x}, Y={slide_mpp_y} um/px)", flush=True)
        model = load_model(model_path, device)
        print(f"model loaded in {time.time() - t0:.1f}s", flush=True)

        all_features: list[dict[str, Any]] = []
        all_counts: dict[str, dict[str, int]] = {}
        all_summaries: dict[str, dict[str, Any]] = {}

        skipped_too_small = 0
        for i, roi in enumerate(rois):
            rid = str(roi.get("id", f"roi_{i}"))
            rx = max(0, int(roi["x"]))
            ry = max(0, int(roi["y"]))
            rw = min(int(roi["w"]), slide_w - rx)
            rh = min(int(roi["h"]), slide_h - ry)
            if rw <= 0 or rh <= 0:
                print(f"  roi {rid}: degenerate after clipping ({rw}x{rh}), skipping", flush=True)
                continue
            if rw < min_roi_size or rh < min_roi_size:
                print(
                    f"  roi {rid}: too small ({rw}x{rh}, minimum is {min_roi_size}x{min_roi_size}), skipping",
                    flush=True,
                )
                skipped_too_small += 1
                continue

            shape_mask: np.ndarray | None = None
            shape_note = "bbox"
            shape_wkt_str = roi.get("shape_wkt")
            if shape_wkt_str:
                try:
                    shape_geom = shapely_wkt.loads(shape_wkt_str)
                    if not shape_geom.is_valid:
                        shape_geom = make_valid(shape_geom)
                    shape_mask = rasterize_shape_to_roi_mask(shape_geom, rx, ry, rw, rh)
                    coverage = float(shape_mask.sum()) / max(1, rw * rh)
                    shape_note = f"shape ({coverage * 100:.0f}% of bbox)"
                except Exception as e:
                    print(f"  roi {rid}: WARNING failed to parse shape_wkt ({e}); falling back to bbox-only", flush=True)
                    shape_mask = None
                    shape_note = "bbox (shape_wkt parse error)"

            print(f"  roi {rid}: ({rx},{ry}) {rw}x{rh} [{shape_note}]", flush=True)

            t_roi = time.time()
            mask, prob_u8, prob_ds = run_roi(
                slide, model, device, rx, ry, rw, rh,
                patch_size=patch_size, stride=stride, tissue_std=tissue_std,
                shape_mask=shape_mask, target_mpp=target_mpp, input_mode=input_mode,
            )
            features, counts, roi_summary = mask_to_features(
                mask,
                x_offset=rx, y_offset=ry,
                min_area=min_area,
                parent_id=rid,
                feature_id_prefix=f"{rid}_",
                mpp_um=slide_mpp,
                prob_u8=prob_u8,
                prob_ds=prob_ds,
                classes=classes,
                entropy_threshold=entropy_threshold,
                confidence_threshold=confidence_threshold,
            )
            elapsed = time.time() - t_roi
            total_polys = sum(counts.values())
            print(
                f"    inference + vectorize: {elapsed:.1f}s, {total_polys} polygon(s) "
                f"(mean conf={roi_summary['mean_confidence']}, "
                f"mean H={roi_summary['mean_entropy_bits']} bits, "
                f"uncertain={roi_summary['uncertain_pct']}%)",
                flush=True,
            )
            for cls_name, n in counts.items():
                if n:
                    print(f"      {cls_name}: {n}", flush=True)

            all_features.extend(features)
            all_counts[rid] = counts
            all_summaries[rid] = roi_summary
    except CalibrationError as exc:
        print(f"ERROR: calibration: {exc}", file=sys.stderr)
        return 2
    finally:
        slide.close()

    geojson = {
        "type": "FeatureCollection",
        "features": all_features,
        "metadata": {
            "slide_path": slide_path,
            "slide_mpp_um": slide_mpp,
            "slide_mpp_x_um": slide_mpp_x,
            "slide_mpp_y_um": slide_mpp_y,
            "calibration_source": "OpenSlide level-0 metadata",
            "model_path": model_path,
            "patch_size": patch_size,
            "min_area": min_area,
            "target_mpp": target_mpp,
            "label_scheme": label_scheme,
            "input_mode": input_mode,
            "entropy_threshold": entropy_threshold,
            "confidence_threshold": confidence_threshold,
            "device": str(device),
            "counts_per_roi": all_counts,
            "summary_per_roi": all_summaries,
            "manuscript_reference": MANUSCRIPT_CITATION,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(geojson, indent=2), encoding="utf-8")
    total_features = len(all_features)
    print(f"\nwrote {total_features} feature(s) to {output_path}", flush=True)

    if output_xlsx_path:
        try:
            xlsx_target = Path(output_xlsx_path)
            write_excel_report(
                xlsx_target,
                slide_path=slide_path,
                model_path=model_path,
                counts_per_roi=all_counts,
                summaries_per_roi=all_summaries,
                features=all_features,
                classes=classes,
                metadata={
                    "slide_mpp_um": slide_mpp,
                    "slide_mpp_x_um": slide_mpp_x,
                    "slide_mpp_y_um": slide_mpp_y,
                    "calibration_source": "OpenSlide level-0 metadata",
                    "patch_size": patch_size,
                    "stride": stride,
                    "min_area": min_area,
                    "min_roi_size": min_roi_size,
                    "tissue_std": tissue_std,
                    "target_mpp": target_mpp,
                    "label_scheme": label_scheme,
                    "input_mode": input_mode,
                    "entropy_threshold": entropy_threshold,
                    "confidence_threshold": confidence_threshold,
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
