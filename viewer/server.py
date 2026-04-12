"""
Hepatocyte cohort viewer server.

A small Flask backend that exposes the entire cohort of processed slides as a
web app. No tile pyramids are pre-generated on disk:

  - Source tiles are served on-demand from `openslide.deepzoom.DeepZoomGenerator`
    which reads the SVS pyramid natively (~5-10 ms per tile).
  - Visual overlay tiles are built on-demand from `patches/predict_patches/`,
    composited into RGBA PNGs in memory.

The result: cohort viewer with **zero pre-generated tile files**, eliminating
the multi-gigabyte source pyramid that the static `build_viewer.py` mode
would otherwise consume per slide (most of which was filesystem cluster
overhead from K: drive's large allocation units, not actual JPEG bytes).

Routes
------

  GET  /                                    cohort index page
  GET  /case/<case>/<slide>/                viewer.html for one case
  GET  /case/<case>/<slide>/manifest.json   case metadata + counts
  GET  /case/<case>/<slide>/source.dzi      DZI XML (jpeg, on-the-fly)
  GET  /case/<case>/<slide>/source_files/<level>/<col>_<row>.jpeg
                                            JPEG tile from openslide
  GET  /case/<case>/<slide>/visual.dzi      DZI XML (png, on-the-fly)
  GET  /case/<case>/<slide>/visual_files/<level>/<col>_<row>.png
                                            RGBA PNG tile built from
                                            predict_patches + class LUT
  GET  /case/<case>/<slide>/notes.json      pathologist notes (server-side)
  POST /case/<case>/<slide>/notes.json      save notes
  GET  /case/<case>/<slide>/viewer.html|.js|.css   static viewer files

Cases are discovered by scanning PIPELINE_OUTPUT for directories containing
`morphometry/morphometry_report.xlsx` (the natural sentinel produced by the
segmentation pipeline). The discovery is re-run on every index page load so
new slides appear without restarting the server.

Usage:
    venv\\Scripts\\python.exe viewer\\server.py
    venv\\Scripts\\python.exe viewer\\server.py --port 8000 --host 127.0.0.1
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import openslide
from openslide.deepzoom import DeepZoomGenerator

from flask import Flask, Response, abort, jsonify, make_response, render_template, request, send_file, send_from_directory


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PIPELINE_OUTPUT = Path(r"K:\liver-tru-cut-medical\data\hepatocyte-app-pipeline-output")
EXTRACTED_ROOT = Path(r"K:\liver-tru-cut-medical\extractedData")

TILE_SIZE = 254
OVERLAP = 1
JPEG_QUALITY = 80
PATCH_SIZE = 512
OVERLAY_ALPHA = 140

# In-process tile cache: each cached entry is the encoded tile bytes ready
# to serve. Sized to roughly cover a few zoom-pan sessions per case without
# eating much RAM (each tile is ~3-9 KB, so 2000 tiles ~= 10-20 MB per cache).
TILE_CACHE_SIZE = 2000

# HTTP cache header for tiles: tiles are deterministic for a given
# (case, level, col, row) URL, so the browser can cache them forever.
# We use "immutable" so the browser doesn't even revalidate.
TILE_CACHE_HEADER = "public, max-age=31536000, immutable"

CLASSES = [
    {"index": 1, "name": "balloon_dystrophy", "label": "Balloon dystrophy", "color": [204, 51, 51]},
    {"index": 2, "name": "mesenchymal_cells", "label": "Mesenchymal",       "color": [76, 178, 76]},
    {"index": 3, "name": "non_nuclear",       "label": "Non-nuclear",       "color": [255, 229, 76]},
    {"index": 4, "name": "relatively_normal", "label": "Normal",            "color": [25, 127, 204]},
    {"index": 5, "name": "steatosis",         "label": "Steatosis",         "color": [102, 25, 153]},
]

VIEWER_DIR = Path(__file__).parent  # location of viewer.html / viewer.js / viewer.css


# ---------------------------------------------------------------------------
# Per-case state. Cached LRU so we don't reopen the SVS on every tile request.
# openslide is NOT thread-safe, so all access to a Case's slide/dz handle is
# serialized via a per-case lock.
# ---------------------------------------------------------------------------

@dataclass
class Case:
    case_name: str
    slide_name: str
    out_dir: Path
    svs_path: Path
    width: int
    height: int
    max_level: int
    mpp_x: float
    mpp_y: float
    magnification: str
    counts: dict[str, int]
    predict_patches: dict[tuple[int, int], Path]
    runs: dict[str, dict[tuple[int, int], Path]]  # run_name -> patches dict
    lut: np.ndarray
    slide: openslide.OpenSlide = field(repr=False)
    dz: DeepZoomGenerator = field(repr=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def case_id(self) -> str:
        return f"{self.case_name}/{self.slide_name}"


def build_class_lut() -> np.ndarray:
    """256-entry RGBA LUT. Class 0 (and any unmapped index) is fully transparent."""
    lut = np.zeros((256, 4), dtype=np.uint8)
    for cls in CLASSES:
        idx = cls["index"]
        r, g, b = cls["color"]
        lut[idx] = [r, g, b, OVERLAY_ALPHA]
    return lut


_LUT = build_class_lut()


def _load_predict_patches(predict_dir: Path) -> dict[tuple[int, int], Path]:
    pat = re.compile(r"predict_(\d+)_(\d+)\.png$", re.IGNORECASE)
    out: dict[tuple[int, int], Path] = {}
    if not predict_dir.is_dir():
        return out
    for f in predict_dir.iterdir():
        m = pat.match(f.name)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = f
    return out


# Map of human-readable labels for known run directory suffixes.
_RUN_LABELS = {
    "default": "Default",
    "mpp_adjusted": "MPP-adjusted (40x equiv.)",
    "native": "Native resolution",
}


def _discover_runs(patches_dir: Path) -> dict[str, dict[tuple[int, int], Path]]:
    """Scan for predict_patches* directories and return {run_name: patches_dict}.

    - ``predict_patches/``          -> run name ``"default"``
    - ``predict_patches_<suffix>/`` -> run name ``<suffix>``
    """
    runs: dict[str, dict[tuple[int, int], Path]] = {}
    parent = patches_dir.parent  # the ``patches/`` directory
    if not parent.is_dir():
        return runs
    for d in sorted(parent.iterdir()):
        if not d.is_dir():
            continue
        if d.name == "predict_patches":
            runs["default"] = _load_predict_patches(d)
        elif d.name.startswith("predict_patches_"):
            suffix = d.name[len("predict_patches_"):]
            if suffix:
                runs[suffix] = _load_predict_patches(d)
    return runs


def _read_morphometry_counts(out_dir: Path) -> dict[str, int]:
    xlsx = out_dir / "morphometry" / "morphometry_report.xlsx"
    if not xlsx.exists():
        return {}
    df = pd.read_excel(xlsx)
    cols_lower = {c.lower(): c for c in df.columns}
    cls_col = cols_lower.get("class") or list(df.columns)[-2]
    cnt_col = cols_lower.get("counts") or cols_lower.get("count") or list(df.columns)[-1]
    return {str(row[cls_col]): int(row[cnt_col]) for _, row in df.iterrows()}


def _discover_svs(case_name: str, slide_name: str) -> Path:
    """Locate the SVS file for a (case, slide) pair under EXTRACTED_ROOT."""
    direct = EXTRACTED_ROOT / case_name / f"{slide_name}.svs"
    if direct.exists():
        return direct
    # Fall back: glob for any SVS under that case folder.
    extracted_case = EXTRACTED_ROOT / case_name
    if extracted_case.exists():
        for p in extracted_case.glob("*.svs"):
            if p.stem == slide_name:
                return p
        # Last resort: any SVS in the case folder
        candidates = list(extracted_case.glob("*.svs"))
        if candidates:
            return candidates[0]
    raise FileNotFoundError(f"SVS not found for {case_name}/{slide_name}")


@lru_cache(maxsize=8)
def get_case(case_name: str, slide_name: str) -> Case | None:
    """Return a cached Case object, or None if the case doesn't exist."""
    out_dir = PIPELINE_OUTPUT / case_name / slide_name
    if not (out_dir / "morphometry" / "morphometry_report.xlsx").exists():
        return None
    try:
        svs_path = _discover_svs(case_name, slide_name)
    except FileNotFoundError:
        return None

    slide = openslide.OpenSlide(str(svs_path))
    dz = DeepZoomGenerator(slide, tile_size=TILE_SIZE, overlap=OVERLAP, limit_bounds=False)
    width, height = slide.level_dimensions[0]
    runs = _discover_runs(out_dir / "patches" / "predict_patches")
    case = Case(
        case_name=case_name,
        slide_name=slide_name,
        out_dir=out_dir,
        svs_path=svs_path,
        width=width,
        height=height,
        max_level=dz.level_count - 1,
        mpp_x=float(slide.properties.get("openslide.mpp-x", 0) or 0),
        mpp_y=float(slide.properties.get("openslide.mpp-y", 0) or 0),
        magnification=slide.properties.get("aperio.AppMag", "") or "",
        counts=_read_morphometry_counts(out_dir),
        predict_patches=runs.get("default", {}),
        runs=runs,
        lut=_LUT,
        slide=slide,
        dz=dz,
    )
    return case


# ---------------------------------------------------------------------------
# Cohort discovery
# ---------------------------------------------------------------------------

def discover_cohort() -> list[dict]:
    """Scan PIPELINE_OUTPUT for processed slides and return summary cards.

    Cheap — only reads morphometry_report.xlsx for each case (no SVS open),
    so it's fine to call on every cohort-index page load.
    """
    out: list[dict] = []
    if not PIPELINE_OUTPUT.is_dir():
        return out

    for case_dir in sorted(PIPELINE_OUTPUT.iterdir()):
        if not case_dir.is_dir():
            continue
        for slide_dir in sorted(case_dir.iterdir()):
            if not slide_dir.is_dir():
                continue
            xlsx = slide_dir / "morphometry" / "morphometry_report.xlsx"
            if not xlsx.exists():
                continue
            counts = _read_morphometry_counts(slide_dir)
            total = sum(counts.values())
            hep_total = (
                counts.get("relatively_normal", 0)
                + counts.get("steatosis", 0)
                + counts.get("balloon_dystrophy", 0)
            )
            steatosis_pct = (
                counts.get("steatosis", 0) / hep_total * 100 if hep_total else None
            )
            balloon_pct = (
                counts.get("balloon_dystrophy", 0) / hep_total * 100 if hep_total else None
            )

            # Try to find SVS for dimensions; fall back to "?" if missing.
            try:
                svs = _discover_svs(case_dir.name, slide_dir.name)
                with openslide.OpenSlide(str(svs)) as s:
                    w, h = s.level_dimensions[0]
                    mpp = float(s.properties.get("openslide.mpp-x", 0) or 0)
                    mag = s.properties.get("aperio.AppMag", "") or ""
            except (FileNotFoundError, openslide.OpenSlideError):
                w = h = 0
                mpp = 0.0
                mag = ""

            out.append(
                {
                    "case": case_dir.name,
                    "slide": slide_dir.name,
                    "case_path": f"{case_dir.name}/{slide_dir.name}",
                    "width": w,
                    "height": h,
                    "mpp": mpp,
                    "magnification": mag,
                    "total_cells": total,
                    "counts": counts,
                    "steatosis_pct": steatosis_pct,
                    "balloon_pct": balloon_pct,
                }
            )
    return out


# ---------------------------------------------------------------------------
# DZI XML helpers
# ---------------------------------------------------------------------------

def make_dzi_xml(width: int, height: int, fmt: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Image xmlns="http://schemas.microsoft.com/deepzoom/2008"\n'
        f'       Format="{fmt}"\n'
        f'       Overlap="{OVERLAP}"\n'
        f'       TileSize="{TILE_SIZE}">\n'
        f'  <Size Width="{width}" Height="{height}"/>\n'
        '</Image>\n'
    )


# ---------------------------------------------------------------------------
# Visual tile rendering (on-demand from predict_patches)
# ---------------------------------------------------------------------------

def render_visual_tile(case: Case, level: int, col: int, row: int,
                       patches: dict[tuple[int, int], Path] | None = None) -> Image.Image | None:
    """Build the RGBA overlay tile for (level, col, row), or return None if there
    is no overlay content for this tile (sparse skip).

    *patches* overrides which predict_patches dict to use (for multi-run support).
    """
    if patches is None:
        patches = case.predict_patches
    if not (0 <= level <= case.max_level):
        return None

    scale = 2 ** (case.max_level - level)  # level-0 px per level-k px

    # Image dims at this DZI level (matching openslide-deepzoom's math).
    cols, rows = case.dz.level_tiles[level]
    if not (0 <= col < cols and 0 <= row < rows):
        return None
    level_w, level_h = case.dz.level_dimensions[level]

    # Tile pixel rect at level k (NO left/top overlap; right/bottom +1 if not edge).
    tile_x0 = col * TILE_SIZE
    tile_y0 = row * TILE_SIZE
    tile_x1 = min(tile_x0 + TILE_SIZE + (OVERLAP if col + 1 < cols else 0), level_w)
    tile_y1 = min(tile_y0 + TILE_SIZE + (OVERLAP if row + 1 < rows else 0), level_h)
    tile_w = tile_x1 - tile_x0
    tile_h = tile_y1 - tile_y0
    if tile_w <= 0 or tile_h <= 0:
        return None

    # Convert to slide level-0 coordinates.
    l0_x0 = tile_x0 * scale
    l0_y0 = tile_y0 * scale
    l0_x1 = min(tile_x1 * scale, case.width)
    l0_y1 = min(tile_y1 * scale, case.height)
    if l0_x1 <= l0_x0 or l0_y1 <= l0_y0:
        return None

    # Find overlapping predict patches.
    px0 = (l0_x0 // PATCH_SIZE) * PATCH_SIZE
    py0 = (l0_y0 // PATCH_SIZE) * PATCH_SIZE

    mask = np.zeros((tile_h, tile_w), dtype=np.uint8)
    any_class = False

    for py in range(py0, l0_y1, PATCH_SIZE):
        for px in range(px0, l0_x1, PATCH_SIZE):
            patch_path = patches.get((px, py))
            if patch_path is None:
                continue

            # Intersection in level-0 coords.
            ix0 = max(l0_x0, px)
            iy0 = max(l0_y0, py)
            ix1 = min(l0_x1, px + PATCH_SIZE)
            iy1 = min(l0_y1, py + PATCH_SIZE)
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            # Slice the patch in patch-local (level-0) coords.
            patch = np.asarray(Image.open(patch_path))
            if patch.ndim == 3:
                patch = patch[..., 0]
            sx0 = ix0 - px
            sy0 = iy0 - py
            sx1 = ix1 - px
            sy1 = iy1 - py
            patch_crop = patch[sy0:sy1, sx0:sx1]

            # Convert intersection to tile-local pixel coords (round to int).
            tx0 = int((ix0 - l0_x0) / scale)
            ty0 = int((iy0 - l0_y0) / scale)
            tx1 = int(round((ix1 - l0_x0) / scale))
            ty1 = int(round((iy1 - l0_y0) / scale))
            if tx1 <= tx0:
                tx1 = tx0 + 1
            if ty1 <= ty0:
                ty1 = ty0 + 1
            tx1 = min(tx1, tile_w)
            ty1 = min(ty1, tile_h)
            target_w = tx1 - tx0
            target_h = ty1 - ty0
            if target_w <= 0 or target_h <= 0:
                continue

            # Resize the patch crop to the tile-local target size with NEAREST
            # so class indices are preserved (no averaging).
            if patch_crop.shape != (target_h, target_w):
                pil = Image.fromarray(patch_crop, mode="L")
                pil = pil.resize((target_w, target_h), Image.NEAREST)
                patch_crop = np.asarray(pil)

            mask[ty0:ty1, tx0:tx1] = patch_crop
            if patch_crop.any():
                any_class = True

    if not any_class:
        return None

    rgba = case.lut[mask]
    return Image.fromarray(rgba, mode="RGBA")


# ---------------------------------------------------------------------------
# Tile-bytes LRU caches.
#
# These cache the encoded JPEG/PNG bytes for a given (case_name, slide_name,
# level, col, row) tuple. First request renders + encodes (slow path); every
# subsequent request returns the cached bytes (microseconds). Combined with
# the HTTP Cache-Control: immutable header, the browser also caches across
# page reloads, so the only "slow" tile fetches are the very first ones in
# a session.
#
# Cache misses on visual tiles return None (sparse-skip, no overlay content);
# we cache the None too so repeated 404s don't re-run the patch lookup.
# ---------------------------------------------------------------------------

# Sentinel for cached "no content" results so None can be cached safely.
_NO_CONTENT = object()


@lru_cache(maxsize=TILE_CACHE_SIZE)
def cached_source_tile(case_name: str, slide_name: str, level: int,
                       col: int, row: int) -> bytes | None:
    """Returns JPEG bytes for a source tile, or None if the tile is invalid."""
    case = get_case(case_name, slide_name)
    if case is None:
        return None
    try:
        with case.lock:
            tile = case.dz.get_tile(level, (col, row))
    except (ValueError, openslide.OpenSlideError):
        return None
    buf = io.BytesIO()
    tile.save(buf, "JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


@lru_cache(maxsize=TILE_CACHE_SIZE)
def cached_visual_tile(case_name: str, slide_name: str, level: int,
                       col: int, row: int,
                       run_name: str = "default") -> bytes | None:
    """Returns RGBA PNG bytes for a visual overlay tile, or None if there is
    no prediction content for that tile (sparse skip).

    *run_name* selects which predict_patches directory to render from.
    """
    case = get_case(case_name, slide_name)
    if case is None:
        return None
    patches = case.runs.get(run_name, case.predict_patches)
    img = render_visual_tile(case, level, col, row, patches=patches)
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=False, compress_level=3)
    return buf.getvalue()


def _tile_response(data: bytes | None, mimetype: str) -> Response:
    if data is None:
        abort(404)
    response = make_response(data)
    response.headers["Content-Type"] = mimetype
    response.headers["Cache-Control"] = TILE_CACHE_HEADER
    return response


# ---------------------------------------------------------------------------
# Notes (server-side per-case persistence)
# ---------------------------------------------------------------------------

def _notes_path(case_name: str, slide_name: str) -> Path:
    return PIPELINE_OUTPUT / case_name / slide_name / "notes.json"


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__, template_folder=str(VIEWER_DIR / "templates"))


@app.route("/")
def index():
    cohort = discover_cohort()
    return render_template("index.html", cases=cohort, total=len(cohort))


@app.route("/case/<case_name>/<slide_name>/")
def case_viewer(case_name: str, slide_name: str):
    case = get_case(case_name, slide_name)
    if case is None:
        abort(404)
    return send_from_directory(VIEWER_DIR, "viewer.html")


@app.route("/case/<case_name>/<slide_name>/viewer.<ext>")
def case_viewer_static(case_name: str, slide_name: str, ext: str):
    if ext not in {"html", "js", "css"}:
        abort(404)
    return send_from_directory(VIEWER_DIR, f"viewer.{ext}")


@app.route("/case/<case_name>/<slide_name>/manifest.json")
def case_manifest(case_name: str, slide_name: str):
    case = get_case(case_name, slide_name)
    if case is None:
        abort(404)
    # Re-discover runs on every manifest request (just a dir listing, ~0 ms)
    # so new/deleted predict_patches_* dirs are reflected without restarting.
    # Replace (not update) so deleted directories disappear from the list.
    fresh_runs = _discover_runs(case.out_dir / "patches" / "predict_patches")
    case.runs = fresh_runs

    # Build run list for the frontend. Only include non-default runs if
    # they actually have patches (the directory might exist but be empty).
    runs = []
    for rn in sorted(case.runs.keys()):
        if rn != "default" and not case.runs[rn]:
            continue  # skip empty alternative runs
        label = _RUN_LABELS.get(rn, rn.replace("_", " ").title())
        dzi = "visual.dzi" if rn == "default" else f"visual_{rn}.dzi"
        runs.append({"name": rn, "label": label, "dzi": dzi})
    # If no runs discovered at all, still include the default entry.
    if not runs:
        runs = [{"name": "default", "label": "Default", "dzi": "visual.dzi"}]

    return jsonify(
        {
            "slide_id": case.slide_name,
            "case": case.case_name,
            "case_path": case.case_id,
            "svs_path": str(case.svs_path),
            "width": case.width,
            "height": case.height,
            "mpp_x": case.mpp_x,
            "mpp_y": case.mpp_y,
            "magnification": case.magnification,
            "tile_size": TILE_SIZE,
            "overlap": OVERLAP,
            "sources": {
                "source": "source.dzi",
                "visual": "visual.dzi",
            },
            "runs": runs,
            "classes": CLASSES,
            "counts": case.counts,
            "back_url": "/",
        }
    )


@app.route("/case/<case_name>/<slide_name>/source.dzi")
def case_source_dzi(case_name: str, slide_name: str):
    case = get_case(case_name, slide_name)
    if case is None:
        abort(404)
    return Response(make_dzi_xml(case.width, case.height, "jpeg"), mimetype="application/xml")


@app.route("/case/<case_name>/<slide_name>/source_files/<int:level>/<int:col>_<int:row>.jpeg")
def case_source_tile(case_name: str, slide_name: str, level: int, col: int, row: int):
    data = cached_source_tile(case_name, slide_name, level, col, row)
    return _tile_response(data, "image/jpeg")


@app.route("/case/<case_name>/<slide_name>/visual.dzi")
def case_visual_dzi(case_name: str, slide_name: str):
    case = get_case(case_name, slide_name)
    if case is None:
        abort(404)
    return Response(make_dzi_xml(case.width, case.height, "png"), mimetype="application/xml")


@app.route("/case/<case_name>/<slide_name>/visual_files/<int:level>/<int:col>_<int:row>.png")
def case_visual_tile(case_name: str, slide_name: str, level: int, col: int, row: int):
    data = cached_visual_tile(case_name, slide_name, level, col, row)
    return _tile_response(data, "image/png")


# --- Named-run routes (OSD derives tile URLs from the DZI path, so
#     visual_<run>.dzi -> visual_<run>_files/<level>/<col>_<row>.png) ---

@app.route("/case/<case_name>/<slide_name>/visual_<run_name>.dzi")
def case_visual_run_dzi(case_name: str, slide_name: str, run_name: str):
    case = get_case(case_name, slide_name)
    if case is None:
        abort(404)
    # Lazy-discover the run if it wasn't known at Case construction time.
    if run_name not in case.runs:
        case.runs.update(_discover_runs(case.out_dir / "patches" / "predict_patches"))
    if run_name not in case.runs:
        abort(404)
    return Response(make_dzi_xml(case.width, case.height, "png"), mimetype="application/xml")


@app.route("/case/<case_name>/<slide_name>/visual_<run_name>_files/<int:level>/<int:col>_<int:row>.png")
def case_visual_run_tile(case_name: str, slide_name: str, run_name: str,
                         level: int, col: int, row: int):
    data = cached_visual_tile(case_name, slide_name, level, col, row,
                              run_name=run_name)
    return _tile_response(data, "image/png")


@app.route("/case/<case_name>/<slide_name>/notes.json", methods=["GET"])
def case_notes_get(case_name: str, slide_name: str):
    p = _notes_path(case_name, slide_name)
    if not p.exists():
        return jsonify({"text": "", "updated_at": None})
    try:
        return Response(p.read_text(encoding="utf-8"), mimetype="application/json")
    except Exception as e:
        abort(500, description=str(e))


@app.route("/case/<case_name>/<slide_name>/notes.json", methods=["POST"])
def case_notes_post(case_name: str, slide_name: str):
    case = get_case(case_name, slide_name)
    if case is None:
        abort(404)
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", ""))
    payload = {
        "case_path": case.case_id,
        "text": text,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    p = _notes_path(case_name, slide_name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return jsonify(payload)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Hepatocyte cohort viewer server.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true",
                    help="Don't auto-open the browser at startup")
    args = ap.parse_args()

    cohort = discover_cohort()
    print(f"Pipeline output: {PIPELINE_OUTPUT}")
    print(f"Discovered {len(cohort)} processed case(s):")
    for c in cohort:
        print(f"  - {c['case_path']}: {c['total_cells']:,} cells")

    url = f"http://{args.host}:{args.port}/"
    print(f"\nServing at {url}")
    print("Press Ctrl+C to stop.\n")

    if not args.no_browser:
        threading.Thread(
            target=lambda: (time.sleep(0.5), webbrowser.open(url)),
            daemon=True,
        ).start()

    # openslide is not thread-safe; we use per-case locks but still serialize
    # at the request level to keep this as bulletproof as possible for v1.
    # If you need parallel cases, set threaded=True (but expect occasional
    # tile errors when multiple browsers hit the same case at once).
    app.run(host=args.host, port=args.port, threaded=True, debug=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
