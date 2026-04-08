"""
End-to-End Image Segmentation Pipeline for Liver Histopathology Analysis

This module implements a complete workflow for semantic segmentation of histopathological
images, specifically designed for liver tissue analysis. The pipeline processes whole-slide
images (WSI) using a pre-trained model and generates segmentation masks with
visual annotations for multiple tissue and cellular classes.

Pipeline Overview:
    1. Load a pre-trained segmentation model from disk
    2. Configure class labels and RGB color mappings for visualization
    3. Process input histopathological images through the segmentation model
    4. Generate and save segmentation masks, visualizations, and analysis outputs
    5. Store results in organized directory structure

Usage:
    Modify input_paths and output_paths lists to specify image sources and
    destination directories. Execute this script to process histopathological images through the segmentation
    pipeline. The pipeline will automatically handle image tiling,
    model inference, and result aggregation for large whole-slide images.

Output Structure:
    - Segmentation masks: Binary or multi-class mask images
    - Visualizations: Color-coded overlay and annotation images

Author: [Melikbekyan Ashot]
Version: 1.0
Last Modified: 2026
"""
import os.path

from end2end import End2EndPipeline
from utils import load_model

if __name__ == '__main__':
    # Path to model file (.pth)
    model_path = os.path.abspath('weights/baseline-1-jit.pth')
    segmentation_model = load_model(model_path)

    # Set class names and colors for visual representations
    class_names = [
        'background',
        'balloon_dystrophy',
        'mesenchymal_cells',
        'non_nuclear',
        'relatively_normal',
        'steatosis'
    ]
    class_colors = {
        0: (0.0, 0.0, 0.0),  # white
        1: (0.8, 0.2, 0.2),  # red
        2: (0.3, 0.7, 0.3),  # green
        3: (1.0, 0.9, 0.3),  # yellow
        4: (0.1, 0.5, 0.8),  # blue
        5: (0.4, 0.1, 0.6)   # purple
    }

    # Path to image
    input_paths = [
        "path/to/source/image"
    ]

    # Path to output directory
    output_paths = [
        "path/to/output/directory"
    ]

    # Run pipeline for each image
    for input_path, output_path in zip(input_paths, output_paths):
        pipeline = End2EndPipeline(
            model=segmentation_model,
            image_path=input_path,
            output_root=output_path,
            class_names=class_names,
            class_colors=class_colors,
            tile_size=2500,
        )
        pipeline.run()
