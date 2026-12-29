import os
from collections import defaultdict
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from .config import CellCounterConfig
from .counter import CellCounter
from .visualizer import InstanceVisualizer


class Reporter:
    """
    Combines cell counting and visualization into a single end-to-end pipeline
    that processes a directory of images and their corresponding segmentation
    masks, saves annotated visualizations, and produces an aggregated Excel
    morphometry report.

    Typical usage::

        reporter = Reporter(
            class_mapping={1: "class A", 2: "class B"},
            palette={1: (1.0, 0.2, 0.2), 2: (0.2, 0.6, 1.0)},
            output_root="results/",
        )
        reporter.run(
            path_to_source_images="data/images/",
            path_to_predicts="data/masks/",
        )

    Attributes:
        class_mapping: Mapping from integer class ID to human-readable class name.
        output_root: Root directory under which all output artefacts are written.
        cell_counter: CellCounter instance used for instance segmentation.
        count_visualizer: InstanceVisualizer instance used for rendering results.
    """

    MORPHOMETRY_DIR_NAME = "morphometry"
    REPORT_FILE_NAME = "morphometry_report.xlsx"

    def __init__(
        self,
        class_mapping: Dict[int, str],
        palette: Dict[int, Tuple[float, float, float]],
        output_root: str,
        config: Optional[CellCounterConfig] = None,
        overlay_alpha: float = 0.35,
        contour_thickness: int = 1,
        font_scale: float = 0.35,
        centroid_radius: int = 3,
    ):
        """
        Initialize Reporter.

        Args:
            class_mapping: Mapping from integer class ID to class name string.
                Passed to both CellCounter and InstanceVisualizer.
            palette: Mapping from class ID to an (R, G, B) color tuple with
                float components in [0, 1]. Passed to InstanceVisualizer.
            output_root: Path to the root output directory. A sub-directory
                named ``morphometry`` will be created inside it on the first
                call to :meth:`run`.
            config: Optional CellCounterConfig controlling algorithm parameters.
                If None, a default CellCounterConfig is used.
            overlay_alpha: Opacity of the semi-transparent instance overlay,
                in [0, 1]. Forwarded to InstanceVisualizer.
            contour_thickness: Pixel thickness of instance contour lines.
                Forwarded to InstanceVisualizer.
            font_scale: Font scale for instance label text.
                Forwarded to InstanceVisualizer.
            centroid_radius: Pixel radius of centroid marker circles.
                Forwarded to InstanceVisualizer.
        """
        self.class_mapping = class_mapping
        self.output_root = output_root

        self.cell_counter = CellCounter(class_mapping, config)
        self.count_visualizer = InstanceVisualizer(
            class_mapping=class_mapping,
            palette=palette,
            overlay_alpha=overlay_alpha,
            contour_thickness=contour_thickness,
            font_scale=font_scale,
            centroid_radius=centroid_radius,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(
        self,
        path_to_source_images: str,
        path_to_predicts: str,
    ) -> pd.DataFrame:
        """
        Execute the full morphometry pipeline for a paired image/mask dataset.

        For every (image, mask) pair the method:
            1. Loads the source image and converts the mask to grayscale.
            2. Runs instance counting via CellCounter.
            3. Renders and saves an annotated visualization PNG.
            4. Accumulates per-image counts.

        After all pairs are processed, an aggregated Excel report is written
        to ``<output_root>/morphometry/morphometry_report.xlsx``.

        Images and masks are paired by iterating both directories in the order
        returned by ``os.listdir``.  For deterministic pairing, ensure both
        directories contain files with matching sorted names.

        Args:
            path_to_source_images: Path to the directory containing source
                images (any format supported by PIL).
            path_to_predicts: Path to the directory containing prediction mask
                images. Each mask is opened in grayscale (``'L'``) mode so
                that pixel values map directly to class IDs.

        Returns:
            A DataFrame with columns ``['class', 'counts']`` containing the
            aggregated instance counts across all processed images. The same
            DataFrame is written to the Excel report file.

        Raises:
            FileNotFoundError: If path_to_source_images or path_to_predicts
                does not exist.
            OSError: If the output morphometry directory cannot be created.

        Notes:
            Individual image processing errors are caught, printed to stdout,
            and skipped so that a single corrupt file does not abort the
            entire run.
        """
        morphometry_dir = self.__prepare_output_dir()
        image_files = sorted(os.listdir(path_to_source_images))
        predict_files = sorted(os.listdir(path_to_predicts))

        wsi_counts = []
        for image_file, predict_file in zip(image_files, predict_files):
            per_image_counts = self.__process_single(
                image_file=image_file,
                predict_file=predict_file,
                path_to_source_images=path_to_source_images,
                path_to_predicts=path_to_predicts,
                morphometry_dir=morphometry_dir,
            )
            if per_image_counts is not None:
                wsi_counts.append(per_image_counts)

        report_df = self.__build_report(wsi_counts, morphometry_dir)
        return report_df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def __prepare_output_dir(self) -> str:
        """
        Create and return the path to the morphometry output directory.

        The directory is created as ``<output_root>/morphometry``. If the
        directory already exists, creation is silently skipped.

        Returns:
            Absolute or relative path string to the morphometry directory.

        Raises:
            OSError: If the directory cannot be created due to permission
                issues or an invalid output_root path.
        """
        morphometry_dir = os.path.join(self.output_root, self.MORPHOMETRY_DIR_NAME)
        os.makedirs(morphometry_dir, exist_ok=True)
        return morphometry_dir

    def __process_single(
        self,
        image_file: str,
        predict_file: str,
        path_to_source_images: str,
        path_to_predicts: str,
        morphometry_dir: str,
    ) -> Optional[Dict[str, int]]:
        """
        Load, count, visualize, and save results for a single image/mask pair.

        The annotated visualization is saved as a PNG file named
        ``<image_stem>_vis.png`` inside morphometry_dir.

        Args:
            image_file: Filename (not full path) of the source image.
            predict_file: Filename (not full path) of the prediction mask.
            path_to_source_images: Directory containing source images.
            path_to_predicts: Directory containing prediction masks.
            morphometry_dir: Directory where visualization PNGs are saved.

        Returns:
            Dictionary mapping class name to instance count for this image,
            or None if an exception occurred during processing.
        """
        try:
            image = np.array(
                Image.open(os.path.join(path_to_source_images, image_file))
            )
            mask = np.array(
                Image.open(os.path.join(path_to_predicts, predict_file)).convert("L")
            )

            region_counts, labeled = self.cell_counter.count(mask)
            vis = self.count_visualizer.draw(image, labeled, region_counts)

            stem = os.path.splitext(image_file)[0]
            out_path = os.path.join(morphometry_dir, f"{stem}_vis.png")
            Image.fromarray(vis).save(out_path)

            return region_counts

        except Exception as e:
            print(f"[Reporter] Skipping '{image_file}': {e}")
            return None

    def __build_report(
        self,
        wsi_counts: list,
        morphometry_dir: str,
    ) -> pd.DataFrame:
        """
        Aggregate per-image counts, write an Excel report, and return the result.

        Counts from all successfully processed images are summed class-wise
        into a single flat DataFrame that is persisted as an .xlsx file.

        Args:
            wsi_counts: List of per-image count dictionaries, each mapping
                class name to an integer instance count.
            morphometry_dir: Directory where the Excel report file is written.

        Returns:
            DataFrame with columns ``['class', 'counts']`` where each row
            corresponds to one segmentation class and its total instance count
            across all processed images.
        """
        counts: Dict[str, int] = defaultdict(lambda: 0)
        for wsi_count in wsi_counts:
            for cls, value in wsi_count.items():
                counts[cls] += value

        report_df = pd.DataFrame(
            data=list(counts.items()),
            columns=["class", "counts"],
        )

        report_path = os.path.join(morphometry_dir, self.REPORT_FILE_NAME)
        report_df.to_excel(report_path, index=False)
        print(f"Morphometry report saved to: {report_path}")

        return report_df
