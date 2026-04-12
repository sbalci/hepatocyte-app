"""
Rerun inference on an existing pipeline output with MPP-aware patch reading.

This produces a second set of predict_patches (e.g. predict_patches_mpp_adjusted/)
alongside the original predict_patches/ so the cohort viewer can show both overlays
side by side for comparison.

The key difference: the original pipeline reads 512x512 px at native level-0
resolution. On 20x slides (MPP ~0.50) this means the model sees tissue at half
the magnification it was trained on (40x, MPP ~0.25), leading to poor predictions.
This script reads smaller regions (256 px for 20x) and upscales to 512 before
inference, matching the model's expected magnification.

Usage:
    venv\\Scripts\\python.exe viewer\\rerun_with_mpp.py <output_dir> [options]

    # Process one slide:
    venv\\Scripts\\python.exe viewer\\rerun_with_mpp.py ^
        K:\\liver-tru-cut-medical\\data\\hepatocyte-app-pipeline-output\\ANONF23KTK15C\\ANONF23KTK15C_1_1

    # Process all slides:
    venv\\Scripts\\python.exe viewer\\rerun_with_mpp.py --all

    # Custom run name and target MPP:
    venv\\Scripts\\python.exe viewer\\rerun_with_mpp.py <output_dir> --run-name mpp_adjusted --target-mpp 0.25

The output is written to <output_dir>/patches/predict_patches_<run_name>/.
Restart the viewer server to pick up the new run.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

import openslide

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

PIPELINE_OUTPUT = Path(r"K:\liver-tru-cut-medical\data\hepatocyte-app-pipeline-output")
EXTRACTED_ROOT = Path(r"K:\liver-tru-cut-medical\extractedData")
DEFAULT_MODEL = Path(r"K:\hepatocyte-app\weights\baseline-1-jit.pth")

PATCH_SIZE = 512
TARGET_MPP = 0.25  # model was trained at 40x
TISSUE_STD_THRESHOLD = 10

TRANSFORMS = A.Compose([A.ToGray(p=1.0, method="weighted_average")])


# ---------------------------------------------------------------------------
# Helpers (mirror the QuPath inference script and batch pipeline)
# ---------------------------------------------------------------------------

def preprocess_patch(patch: np.ndarray) -> torch.Tensor:
    """HWC uint8 RGB -> CHW float32 [0, 1]."""
    return torch.from_numpy(patch.transpose(2, 0, 1)).float() / 255.0


def postprocess_mask(out: np.ndarray) -> np.ndarray:
    """Raw model output -> (H, W) uint8 class index mask."""
    if out.ndim == 3:
        if out.shape[0] in (1, 3, 4, 5, 6) and out.shape[0] < out.shape[-1]:
            return np.argmax(out, axis=0).astype(np.uint8)
        return np.argmax(out, axis=-1).astype(np.uint8)
    if out.ndim == 2:
        return out.astype(np.uint8)
    raise ValueError(f"unexpected mask shape: {out.shape}")


def compute_mpp_scale(slide: openslide.OpenSlide, target_mpp: float) -> float:
    """Return slide_mpp / target_mpp. >1 means slide is lower-mag than target."""
    slide_mpp = float(slide.properties.get("openslide.mpp-x", 0) or 0)
    if slide_mpp <= 0 or target_mpp <= 0:
        return 1.0
    return slide_mpp / target_mpp


def discover_svs(case_name: str, slide_name: str) -> Path:
    """Locate SVS for a (case, slide) pair under EXTRACTED_ROOT."""
    direct = EXTRACTED_ROOT / case_name / f"{slide_name}.svs"
    if direct.exists():
        return direct
    case_dir = EXTRACTED_ROOT / case_name
    if case_dir.exists():
        for p in case_dir.glob("*.svs"):
            if p.stem == slide_name:
                return p
        candidates = list(case_dir.glob("*.svs"))
        if candidates:
            return candidates[0]
    raise FileNotFoundError(f"SVS not found for {case_name}/{slide_name}")


# ---------------------------------------------------------------------------
# Main inference loop
# ---------------------------------------------------------------------------

def rerun_inference(
    out_dir: Path,
    model_path: Path,
    run_name: str,
    target_mpp: float,
    device_str: str,
    force: bool = False,
) -> dict:
    """Run MPP-adjusted inference on one slide's pipeline output.

    Returns a summary dict with counts.
    """
    case_name = out_dir.parent.name
    slide_name = out_dir.name

    # Locate the SVS.
    svs_path = discover_svs(case_name, slide_name)

    # Check scale BEFORE doing any heavy work. If the slide is already at
    # (or very close to) the target MPP, the MPP-adjusted run would be
    # identical to the default — skip it entirely.
    slide_for_check = openslide.OpenSlide(str(svs_path))
    scale = compute_mpp_scale(slide_for_check, target_mpp)
    slide_mpp = float(slide_for_check.properties.get("openslide.mpp-x", 0) or 0)
    mag = slide_for_check.properties.get("aperio.AppMag", "?")
    if abs(scale - 1.0) < 0.15:
        slide_for_check.close()
        print(f"  SKIP (already ~{mag}x, scale {scale:.2f} ~ 1.0): "
              f"MPP-adjusted run would be identical to default")
        return {"status": "skipped", "reason": "already at target MPP", "scale": scale}

    # Output directory for this run.
    dest = out_dir / "patches" / f"predict_patches_{run_name}"
    if dest.exists() and not force:
        existing = list(dest.glob("predict_*.png"))
        if existing:
            slide_for_check.close()
            return {"status": "skipped", "reason": "already exists", "patches": len(existing)}
    dest.mkdir(parents=True, exist_ok=True)

    # Device.
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    # Load model.
    model = torch.jit.load(str(model_path), map_location=device)
    model.to(device)
    model.eval()

    # Reuse the slide handle from the check above.
    slide = slide_for_check
    width, height = slide.level_dimensions[0]
    read_size = max(1, int(round(PATCH_SIZE / scale)))
    needs_resize = read_size != PATCH_SIZE

    print(f"  SVS:        {svs_path}")
    print(f"  dimensions: {width} x {height}")
    print(f"  MPP:        {slide_mpp:.4f} (reported {mag}x)")
    print(f"  scale:      {scale:.2f} (read {read_size}px, resize to {PATCH_SIZE}px)")
    print(f"  device:     {device}")
    print(f"  output:     {dest}")

    # Reference: which patches did the original run produce?
    # We iterate the SAME grid so the viewer can overlay both at the same coords.
    orig_patches = out_dir / "patches" / "predict_patches"
    import re
    pat = re.compile(r"predict_(\d+)_(\d+)\.png$", re.IGNORECASE)
    if orig_patches.is_dir():
        coords = []
        for f in orig_patches.iterdir():
            m = pat.match(f.name)
            if m:
                coords.append((int(m.group(1)), int(m.group(2))))
        coords.sort(key=lambda c: (c[1], c[0]))
        print(f"  original patches: {len(coords)} (reusing same grid)")
    else:
        # Fall back: generate the full grid.
        coords = [
            (x, y)
            for y in range(0, height, PATCH_SIZE)
            for x in range(0, width, PATCH_SIZE)
        ]
        print(f"  no original patches found; using full grid ({len(coords)} positions)")

    processed = 0
    skipped_tissue = 0
    t0 = time.time()

    for x, y in tqdm(coords, desc=f"  {slide_name}", unit="patch"):
        # Read the FULL PATCH_SIZE region at level-0 — same spatial coverage
        # as the original pipeline. This keeps the overlay aligned.
        full_pil = slide.read_region((x, y), 0, (PATCH_SIZE, PATCH_SIZE)).convert("RGB")
        full_np = np.array(full_pil)

        # Skip low-variance (non-tissue) patches.
        if full_np.std() < TISSUE_STD_THRESHOLD:
            skipped_tissue += 1
            continue

        # MPP adjustment: downscale to match the physical FOV the model was
        # trained on (e.g. 512→256 for 20x→40x), then upscale BACK to 512
        # so the model receives its expected input size. The round-trip
        # (down then up) makes the model see tissue at 40x-equivalent
        # magnification while the 512x512 output mask maps 1:1 to the
        # 512x512 level-0 area — no mask rescaling needed.
        if needs_resize:
            model_input = full_pil.resize((read_size, read_size), Image.LANCZOS)
            model_input = model_input.resize((PATCH_SIZE, PATCH_SIZE), Image.LANCZOS)
        else:
            model_input = full_pil
        patch_np = np.array(model_input)

        # Apply the same transform as the training pipeline.
        transformed = TRANSFORMS(image=patch_np)["image"]
        tensor = preprocess_patch(transformed).unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(tensor)
        mask = postprocess_mask(out.cpu().numpy()[0])

        # Mask is already PATCH_SIZE x PATCH_SIZE and maps directly to the
        # level-0 area [x, x+512) x [y, y+512). No resize needed.
        Image.fromarray(mask, mode="L").save(str(dest / f"predict_{x}_{y}.png"))
        processed += 1

    slide.close()
    elapsed = time.time() - t0

    print(f"  done: {processed} patches in {elapsed:.1f}s "
          f"({skipped_tissue} skipped low-variance)")

    return {
        "status": "ok",
        "patches": processed,
        "skipped": skipped_tissue,
        "elapsed": elapsed,
        "scale": scale,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def find_all_output_dirs() -> list[Path]:
    """Find all processed slide directories under PIPELINE_OUTPUT."""
    dirs = []
    if not PIPELINE_OUTPUT.is_dir():
        return dirs
    for case_dir in sorted(PIPELINE_OUTPUT.iterdir()):
        if not case_dir.is_dir():
            continue
        for slide_dir in sorted(case_dir.iterdir()):
            if not slide_dir.is_dir():
                continue
            if (slide_dir / "morphometry" / "morphometry_report.xlsx").exists():
                dirs.append(slide_dir)
    return dirs


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Rerun inference with MPP-aware patch reading for comparison."
    )
    ap.add_argument("output_dir", nargs="?", type=Path,
                    help="Pipeline output dir for one slide")
    ap.add_argument("--all", action="store_true",
                    help="Process all slides under PIPELINE_OUTPUT")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                    help="TorchScript model checkpoint")
    ap.add_argument("--run-name", default="mpp_adjusted",
                    help="Name for the output directory suffix (default: mpp_adjusted)")
    ap.add_argument("--target-mpp", type=float, default=TARGET_MPP,
                    help=f"Target MPP for the model (default: {TARGET_MPP})")
    ap.add_argument("--device", default="auto",
                    help="Device: auto, cuda, cpu")
    ap.add_argument("--force", action="store_true",
                    help="Overwrite existing run output")
    args = ap.parse_args()

    if not args.output_dir and not args.all:
        ap.error("Provide an output_dir or use --all")

    if args.all:
        dirs = find_all_output_dirs()
        if not dirs:
            print(f"No processed slides found under {PIPELINE_OUTPUT}")
            return 1
        print(f"Found {len(dirs)} processed slide(s).")
    else:
        if not args.output_dir.is_dir():
            print(f"ERROR: {args.output_dir} does not exist")
            return 1
        dirs = [args.output_dir]

    total_patches = 0
    for i, d in enumerate(dirs):
        print(f"\n[{i+1}/{len(dirs)}] {d.parent.name}/{d.name}")
        result = rerun_inference(
            d, args.model, args.run_name, args.target_mpp, args.device, args.force)
        if result["status"] == "skipped":
            reason = result["reason"]
            patches = result.get("patches", 0)
            if patches:
                print(f"  SKIPPED: {reason} ({patches} patches). Use --force to overwrite.")
            else:
                print(f"  SKIPPED: {reason}")
        else:
            total_patches += result["patches"]

    print(f"\nDone. {total_patches} patches written across {len(dirs)} slide(s).")
    print(f"Run name: predict_patches_{args.run_name}")
    print("Restart the viewer server to see the new run in the overlay selector.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
