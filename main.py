"""
End-to-End Image Segmentation Pipeline for Liver Histopathology Analysis

Dynamically discovers all extracted SVS slides under
K:\\liver-tru-cut-medical\\extractedData\\ and runs the segmentation + assembly +
morphometry pipeline on each one that hasn't already been processed.

Convention:
    K:\\liver-tru-cut-medical\\extractedData\\<case>\\<slide>.svs
        ↓
    K:\\liver-tru-cut-medical\\data\\hepatocyte-app-pipeline-output\\<case>\\<slide>\\

A slide is treated as "already processed" if its output directory contains
morphometry/morphometry_report.xlsx. Such slides are skipped.

To process a new slide: drop the zip into K:\\liver-tru-cut-medical\\rawData\\,
extract into K:\\liver-tru-cut-medical\\extractedData\\<case>\\, and re-run this
script. No code edits required.

CLI overrides:
    python main.py                       # process all unprocessed slides
    python main.py --case ANON902ITK1MA  # process all slides for one case only
    python main.py --slide path/to.svs   # process a single slide explicitly
    python main.py --force               # re-process slides even if output exists
    python main.py --list                # list discovered slides without running

Author: [Melikbekyan Ashot] (original); dynamic discovery added later.
"""
from __future__ import annotations

import argparse
import glob
import os.path
import sys
import time
from pathlib import Path

from end2end import End2EndPipeline
from utils import load_model


EXTRACTED_ROOT = Path(r"K:\liver-tru-cut-medical\extractedData")
PIPELINE_OUTPUT_ROOT = Path(r"K:\liver-tru-cut-medical\data\hepatocyte-app-pipeline-output")
MODEL_PATH = Path("weights/baseline-1-jit.pth").resolve()

CLASS_NAMES = [
    "background",
    "balloon_dystrophy",
    "mesenchymal_cells",
    "non_nuclear",
    "relatively_normal",
    "steatosis",
]
CLASS_COLORS = {
    0: (0.0, 0.0, 0.0),  # background — black, excluded from morphometry
    1: (0.8, 0.2, 0.2),  # balloon_dystrophy — red
    2: (0.3, 0.7, 0.3),  # mesenchymal_cells — green
    3: (1.0, 0.9, 0.3),  # non_nuclear — yellow
    4: (0.1, 0.5, 0.8),  # relatively_normal — blue
    5: (0.4, 0.1, 0.6),  # steatosis — purple
}


def discover_slides() -> list[tuple[Path, Path]]:
    """Find all extracted SVS files and pair them with output directories.

    Walks EXTRACTED_ROOT/<case>/<slide>.svs and produces a sorted list of
    (svs_path, output_dir) pairs. Output dir convention is
    PIPELINE_OUTPUT_ROOT/<case>/<slide_basename>/.

    Returns ALL pairs (including already-processed ones) — caller decides
    whether to skip via is_processed().
    """
    pairs: list[tuple[Path, Path]] = []
    if not EXTRACTED_ROOT.is_dir():
        print(f"WARNING: extracted root does not exist: {EXTRACTED_ROOT}")
        return pairs

    for svs_path in sorted(EXTRACTED_ROOT.glob("*/*.svs")):
        case = svs_path.parent.name
        slide = svs_path.stem
        out_dir = PIPELINE_OUTPUT_ROOT / case / slide
        pairs.append((svs_path, out_dir))
    return pairs


def is_processed(out_dir: Path) -> bool:
    """A slide is considered processed if its morphometry report exists."""
    return (out_dir / "morphometry" / "morphometry_report.xlsx").exists()


def run_one(model, svs_path: Path, out_dir: Path) -> None:
    print(f"\n{'='*70}")
    print(f"Processing: {svs_path}")
    print(f"Output:     {out_dir}")
    print(f"{'='*70}")
    t0 = time.time()
    pipeline = End2EndPipeline(
        model=model,
        image_path=str(svs_path),
        output_root=str(out_dir),
        class_names=CLASS_NAMES,
        class_colors=CLASS_COLORS,
        tile_size=2500,
    )
    pipeline.run()
    print(f"\nFinished in {(time.time() - t0)/60:.1f} min: {svs_path.name}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run the segmentation pipeline on all extracted slides.",
    )
    ap.add_argument("--case", help="Process only slides in one case folder")
    ap.add_argument("--slide", type=Path,
                    help="Process one explicit SVS file (overrides discovery)")
    ap.add_argument("--force", action="store_true",
                    help="Re-process slides even if output already exists")
    ap.add_argument("--list", action="store_true",
                    help="List discovered slides and their status, then exit")
    args = ap.parse_args()

    # Discover (or use --slide override).
    if args.slide is not None:
        if not args.slide.exists():
            print(f"ERROR: --slide path does not exist: {args.slide}", file=sys.stderr)
            return 2
        case = args.slide.parent.name
        out_dir = PIPELINE_OUTPUT_ROOT / case / args.slide.stem
        candidates = [(args.slide.resolve(), out_dir)]
    else:
        candidates = discover_slides()
        if args.case:
            candidates = [(s, o) for s, o in candidates if s.parent.name == args.case]

    if not candidates:
        print("No slides found.")
        if args.case:
            print(f"  (filtered by --case {args.case})")
        return 0

    # Print discovery summary.
    print(f"Discovered {len(candidates)} slide(s) under {EXTRACTED_ROOT}:")
    todo: list[tuple[Path, Path]] = []
    for svs, out in candidates:
        status = "DONE" if is_processed(out) else "TODO"
        if args.force or status == "TODO":
            todo.append((svs, out))
        marker = "  " if args.force or status == "TODO" else "* "
        print(f"  {marker}[{status}] {svs.parent.name}/{svs.name}")

    if args.list:
        print(f"\n{len(todo)} slide(s) would be processed "
              f"({'force' if args.force else 'unprocessed only'}).")
        return 0

    if not todo:
        print("\nAll discovered slides are already processed. "
              "Use --force to re-process.")
        return 0

    # Load model once and process each slide.
    print(f"\nLoading model: {MODEL_PATH}")
    if not MODEL_PATH.exists():
        print(f"ERROR: model not found at {MODEL_PATH}", file=sys.stderr)
        return 2
    model = load_model(str(MODEL_PATH))

    print(f"\nWill process {len(todo)} slide(s):")
    for svs, _ in todo:
        print(f"  - {svs.parent.name}/{svs.name}")

    overall_t0 = time.time()
    for i, (svs, out) in enumerate(todo, 1):
        print(f"\n>>> Slide {i}/{len(todo)}")
        try:
            run_one(model, svs, out)
        except Exception as e:
            print(f"ERROR processing {svs}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            # Continue to the next slide rather than aborting the whole batch.

    elapsed = (time.time() - overall_t0) / 60
    print(f"\n{'='*70}")
    print(f"Batch finished in {elapsed:.1f} min ({len(todo)} slide(s))")
    print(f"{'='*70}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
