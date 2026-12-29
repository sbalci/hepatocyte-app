"""
Prediction Visualization Module

This module provides utilities for visualizing model predictions on images with segmentation masks.
It allows overlaying colored masks on images and generating annotated visualization plots with
optional legends indicating class labels and their corresponding colors.

The PredictVisualizer class handles the conversion of prediction masks into color-coded visual
representations and manages the rendering of these visualizations to image files.
"""
from typing import Tuple, Dict, List

import numpy as np
from matplotlib import pyplot as plt


class PredictVisualizer:
    """
    A visualization utility for displaying model predictions on images with color-coded segmentation masks.

    This class manages the visual representation of segmentation predictions by overlaying colored masks
    on the original images. It supports customizable class colors and names, automatic legend generation,
    and flexible figure sizing and styling options.

    Attributes:
        class_colors (Dict[int, Tuple[float, float, float]]): A dictionary mapping class indices to RGB color tuples.
            Each tuple contains float values in the range [0, 1] representing (R, G, B) components.
        class_names (List[str]): A list of human-readable class names corresponding to class indices.
            The index in this list matches the class index used in masks.

    Raises:
        AssertionError: If the number of class names does not match the number of class colors.
    """
    def __init__(
            self,
            class_colors: Dict[int, Tuple[float, float, float]],
            class_names: List[str]
    ):
        """
        Initialize the PredictVisualizer with class color mappings and names.

        Args:
            class_colors (Dict[int, Tuple[float, float, float]]): Mapping of class indices to RGB color tuples.
                RGB values should be in the range [0, 1]. Example: {0: (0, 0, 0), 1: (1, 0, 0), 2: (0, 1, 0)}
            class_names (List[str]): List of class name strings. The length must match the number of entries
                in class_colors. Example: ['background', 'cat', 'dog']

        Raises:
            AssertionError: If len(class_names) != len(class_colors), an assertion error is raised.
        """
        assert len(class_names) == len(class_colors), \
            'class_names and class_colors have to be same size'
        self.class_colors = class_colors
        self.class_names = class_names

    def visualize_predict(self, image, mask, *, filename='predict.png', add_legend=True, **kwargs):
        """
        Generate and save a visualization of predictions overlaid on an image.

        Creates a figure with the original image and a semi-transparent color-coded segmentation mask overlay.
        Optionally includes a legend mapping class names to their corresponding colors. The figure dimensions
        are automatically scaled based on the image size.

        Args:
            image (np.ndarray): Input image array of shape (height, width, channels). Should contain pixel values
                suitable for display (typically in range [0, 255] for uint8 or [0, 1] for float).
            mask (np.ndarray): Segmentation mask array of shape (height, width) containing integer class indices.
                Each pixel value should correspond to a class index in class_colors.
            filename (str, optional): Path where the output visualization image will be saved. Default: 'predict.png'
            add_legend (bool, optional): Whether to include a legend in the visualization. Default: True
            **kwargs: Additional keyword arguments for fine-tuning the visualization:
                - markersize (int): Size of legend marker circles. Default: 6
                - bbox_to_anchor (Tuple[float, float]): Legend position anchor coordinates. Default: (0, 0.5)
                - fontsize (int): Font size for legend text. Default: 4
                - dpi (int): Resolution (dots per inch) for saved figure. Default: 1600
                - pad_inches (float): Padding around figure content. Default: 0

        Returns:
            None

        Note:
            - Figure size is determined by dividing image dimensions by 1000 and rounding to the nearest integer.
            - The mask overlay has 30% opacity (alpha=0.3) to allow the underlying image to be visible.
            - The background class (index 0) is rendered as fully transparent (alpha=0).
            - Non-background classes are rendered as fully opaque (alpha=1).
            - Legend is displayed with adaptive layout: 3 columns if width < height, otherwise 1 column.
            - The first class (background) is excluded from the legend by default.
        """
        color_mask = self.__colorify_mask(mask)
        h, w = round(image.shape[0] / 1e3), round(image.shape[1] / 1e3)
        fig, ax = plt.subplots(1, 1, figsize=(w, h), gridspec_kw={'wspace': 0.05, 'hspace': 0.05})
        ax.imshow(image)
        ax.imshow(color_mask, alpha=0.3)
        ax.axis('off')

        if add_legend:
            legend_elements = [
                plt.Line2D([0], [0], marker='o', color='w', label=self.class_names[i],
                           markerfacecolor=self.class_colors[i], markersize=kwargs.get('markersize', 6))
                for i in range(1, len(self.class_names))
            ]
            fig.legend(
                handles=legend_elements,
                loc='upper right',
                ncol=3 if w < h else 1,
                bbox_to_anchor=kwargs.get('bbox_to_anchor', (0, 0.5)),
                fontsize=kwargs.get('fontsize', 4)
            )
        plt.savefig(
            filename,
            dpi=kwargs.get('dpi', 300), bbox_inches='tight',
            pad_inches=kwargs.get('pad_inches', 0)
        )
        plt.close()

    def __colorify_mask(self, mask):
        """
        Convert a class index mask into a color-coded RGBA image.

        Transforms a single-channel mask containing class indices into a 4-channel RGBA image where each
        class is mapped to its corresponding color. The background class (index 0) is rendered with full
        transparency, while other classes are rendered as opaque.

        Args:
            mask (np.ndarray): Integer mask array of shape (height, width) where each pixel value represents
                a class index that exists in self.class_colors.

        Returns:
            np.ndarray: RGBA image array of shape (height, width, 4) with float values in range [0, 1].
                Each channel represents Red, Green, Blue, and Alpha respectively. The alpha channel is 0
                for background pixels and 1 for all other class pixels.

        Note:
            - The function assumes all class indices in the mask exist in self.class_colors.
            - Output values are in range [0, 1] regardless of input range.
        """
        h, w = mask.shape
        color_mask = np.zeros((h, w, 4))
        for idx, color in self.class_colors.items():
            m = mask == idx
            color_mask[m, :3] = color
            color_mask[m, 3] = 0 if idx == 0 else 1
        return color_mask
