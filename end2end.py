import os
from collections import defaultdict
from typing import Dict, List, Tuple, Any

import albumentations as A
import numpy as np
import pandas as pd
from PIL import Image

from image_tools.image_assembler import ImageAssembler
from image_tools.image_iterators import StandardImageIterator, WholeSlideImageIterator
from morphometry import CellCounter, InstanceVisualizer, CellCounterConfig, Reporter
from segmentation.pipeline import WSISegmentationPipeline
from image_tools.visualizer import PredictVisualizer


class End2EndPipeline:
    """
    A class for running a full WSI image processing cycle:
    1. Patch-based segmentation using a given model.
    2. Reassembling full-size visualizations and masks from patches.
    3. Computing morphometric metrics and saving a report.
    """
    def __init__(
            self,
            model: Any,
            image_path: str,
            output_root: str,
            patch_size: int = 512,
            batch_size: int = 1,
            transforms: A.Compose = None,
            class_names: List[str] = None,
            class_colors: Dict[int, Tuple[float, float, float]] = None,
            canvas_width: int = None,
            canvas_height: int = None,
            tile_size: int = 2500,
    ):
        """
        Initializes the end-to-end processing pipeline.

        Args:
            model (Any): A trained segmentation model.
            image_path (str): Path to the source WSI image.
            output_root (str): Root directory to save all outputs.
            patch_size (int): Patch size used to split the image.
            batch_size (int): Model batch size.
            transforms (A.Compose, optional): Albumentations image transforms.
                                              If None, grayscale conversion is used.
            class_names (List[str], optional): List of class names.
                                               If None, defaults are used.
            class_colors (Dict, optional): Class-to-color mapping.
                                           If None, defaults are used.
            canvas_width (int): Canvas width for image assembly.
            canvas_height (int): Canvas height for image assembly.
            tile_size (int): Tile size used during assembly.
        """
        self.model = model
        self.image_path = image_path
        self.output_root = os.path.abspath(output_root)
        self.canvas_height = canvas_height
        self.canvas_width = canvas_width
        self.tile_size = tile_size
        self.batch_size = batch_size

        # --- Component configuration ---

        # 1. Transforms
        if transforms is None:
            self.transforms = A.Compose([A.ToGray(p=1.0, method="weighted_average")])
        else:
            self.transforms = transforms

        # 2. WSI data processor
        file_name, extension = os.path.splitext(self.image_path)
        print(file_name, extension)
        if extension == '.png':
            self.wsi_processor = StandardImageIterator(
                file_path=self.image_path,
                patch_size=patch_size,
                transforms=self.transforms
            )
        elif extension in {'.svs', '.tif'}:
            self.wsi_processor = WholeSlideImageIterator(
                file_path=self.image_path,
                patch_size=patch_size,
                transforms=self.transforms
            )
        else:
            raise TypeError('Unsupported image type')
        self.canvas_width, self.canvas_height = self.wsi_processor.get_dimensions()

        # 3. Visualizer
        self.class_names = class_names
        self.class_colors = class_colors
        self.visualizer = PredictVisualizer(
            class_colors=self.class_colors,
            class_names=self.class_names
        )

        # 4. Segmentation pipeline
        self.segmentation_pipe = WSISegmentationPipeline(
            model=self.model,
            data_processor=self.wsi_processor,
            predict_visualizer=self.visualizer,
            batch_size=self.batch_size
        )

        # --- Output paths ---
        self.patches_dir = os.path.join(self.output_root, 'patches')
        morphometry_dir = os.path.join(self.output_root, 'morphometry')

        # 5. Image assembler
        self.assembler = None

        # 6. Morphometry calculator
        index_name_mapping = {
            i: name for i, name in enumerate(self.class_names) if name != 'background'
        }
        config = CellCounterConfig()
        self.cell_counter = CellCounter(index_name_mapping, config)
        self.count_visualizer = InstanceVisualizer(index_name_mapping, self.class_colors)

    def run(self):
        """
        Runs the full image processing workflow.
        """
        print(f"Pipeline started. Results will be saved to: {self.output_root}")

        # Step 1: Patch-based segmentation
        print("Step 1/3: Running segmentation...")
        self.segmentation_pipe.patched_segment(self.patches_dir)
        print("Segmentation completed.")

        # Step 2: Reassemble images from patches
        print("Step 2/3: Assembling output images...")
        assembled_dir = os.path.join(self.output_root, 'assembled')
        assembler = ImageAssembler(
            patch_folder=os.path.join(self.patches_dir, 'visual_patches'),
            total_image_width=self.canvas_width,
            total_image_height=self.canvas_height,
            tile_size=self.tile_size
        )
        assembler.assemble_images()
        assembler.save_canvases(
            os.path.join(assembled_dir, 'visual'),
            base_filename="assembled_vis"
        )

        assembler = ImageAssembler(
            patch_folder=os.path.join(self.patches_dir, 'predict_patches'),
            total_image_width=self.canvas_width,
            total_image_height=self.canvas_height,
            tile_size=self.tile_size
        )
        assembler.assemble_images()
        path_to_predicts = os.path.join(assembled_dir, 'predict')
        assembler.save_canvases(
            path_to_predicts,
            base_filename="assembled_predict"
        )

        assembler = ImageAssembler(
            patch_folder=os.path.join(self.patches_dir, 'source_patches'),
            total_image_width=self.canvas_width,
            total_image_height=self.canvas_height,
            tile_size=self.tile_size
        )
        assembler.assemble_images()
        path_to_source_images = os.path.join(assembled_dir, 'source')
        assembler.save_canvases(
            path_to_source_images,
            base_filename="assembled_src"
        )
        print(f"Assembled images saved to: {assembled_dir}")

        # Step 3: Morphometry computation
        print("Step 3/3: Computing morphometry")
        images = os.listdir(path_to_source_images)
        predicts = os.listdir(path_to_predicts)
        morphometry_dir = os.path.join(self.output_root, 'morphometry')
        os.mkdir(morphometry_dir)
        wsi_counts = []
        for image_file, predict_file in zip(images, predicts):
            try:
                image = np.array(Image.open(os.path.join(path_to_source_images, image_file)))
                mask = np.array(Image.open(os.path.join(path_to_predicts, predict_file)).convert('L'))
                region_counts, labeled = self.cell_counter.count(mask)
                vis = self.count_visualizer.draw(
                    image, labeled, region_counts
                )
                Image \
                    .fromarray(vis) \
                    .save(os.path.join(morphometry_dir, f"{os.path.splitext(image_file)[0]}_vis.png"))
                wsi_counts.append(region_counts)
            except Exception as e:
                print(e)
        morphometry_report_path = os.path.join(morphometry_dir, 'morphometry_report.xlsx')
        counts = defaultdict(lambda: 0)
        for wsi_count in wsi_counts:
            for cls, value in wsi_count.items():
                counts[cls] += value
        pd.DataFrame(data=counts.items(), columns=['class', 'counts']).to_excel(morphometry_report_path)
        print(f"Morphometry report saved to: {morphometry_report_path}")

        print("\nProcessing completed successfully.")
