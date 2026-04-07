"""
WSI Segmentation Pipeline Module

This module provides an end-to-end pipeline for Whole Slide Image (WSI) segmentation.
It processes large images by dividing them into patches, applies a segmentation model
to each patch, and saves the results along with visualizations.

The pipeline handles:
- Patch extraction and processing from whole slide images
- Batch inference with a segmentation model
- Mask post-processing and saving
- Visualization of segmentation results

Dependencies:
    - torch: Deep learning framework
    - PIL: Image processing library
    - numpy: Numerical computing library
    - tqdm: Progress bar library
    - image_iterators: Custom module for image iteration
    - visualizer: Custom module for visualization
"""
import os
from typing import List

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from image_tools.image_iterators import AbstractImageIterator
from image_tools.visualizer import PredictVisualizer


class WSISegmentationPipeline:
    """Class for end-to-end WSI (Whole Slide Image) segmentation.

    This class orchestrates the complete segmentation pipeline, including patch extraction,
    model inference, post-processing, and result visualization for whole slide images.
    It supports batch processing for efficient inference on large images.

    Attributes:
        model (torch.nn.Module): Image segmentation model (should be in eval mode).
        data_processor (AbstractImageIterator): Iterator for extracting patches from images.
        predict_visualizer (PredictVisualizer): Visualizer for segmentation results.
        batch_size (int): Number of patches to process in a single batch.
        device (str): Device to run the model on ('cpu' or 'cuda').
    """
    def __init__(
            self,
            model: torch.nn.Module,
            data_processor: AbstractImageIterator,
            predict_visualizer: PredictVisualizer,
            batch_size: int = 1, device: str = 'cpu'):
        """
        Initialize the WSI segmentation pipeline.

        Args:
            model (torch.nn.Module): Pre-trained segmentation model. Will be moved to the
                specified device and set to evaluation mode.
            data_processor (AbstractImageIterator): Iterator that yields image patches
                with their coordinates (x, y).
            predict_visualizer (PredictVisualizer): Visualizer for creating segmentation
                overlay images.
            batch_size (int, optional): Number of patches to process simultaneously.
                Defaults to 1.
            device (str, optional): Computation device ('cpu' or 'cuda'). If not specified
                and CUDA is available, defaults to 'cuda'; otherwise 'cpu'. Defaults to 'cpu'.
        """
        self.model = model
        self.data_processor = data_processor
        self.predict_visualizer = predict_visualizer
        self.batch_size = batch_size
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()

    def patched_segment(self, patches_save_dir: str = None):
        """
        Perform patch-wise segmentation on a whole slide image.

        Processes the image by extracting patches, filtering out low-variance patches,
        performing batch inference, and saving source patches, prediction masks,
        and visualizations to organized directories.

        Args:
            patches_save_dir (str, optional): Root directory where to save patch results.
                Three subdirectories will be created: 'source_patches', 'predict_patches',
                and 'visual_patches'. Defaults to None.

        Returns:
            None

        Note:
            - Patches with standard deviation < 10 are skipped (low-variance patches).
            - Output structure:
                patches_save_dir/
                ├── source_patches/       (original patch images)
                ├── predict_patches/      (segmentation masks)
                └── visual_patches/       (overlay visualizations)
        """
        src_patches_save_dir, predict_patches_save_dir, visual_patches_save_dir = \
            self._create_folders(patches_save_dir)
        batch = []
        coords = []
        for patch, (x_0, y_0) in tqdm(self.data_processor.get_patches()):
            if patch.std() < 10:
                # skip patches without tissue
                continue
            batch.append(patch)
            coords.append((x_0, y_0))
            if len(batch) == self.batch_size:
                masks = self._predict_batch(batch)
                for image, mask, (x, y) in zip(batch, masks, coords):
                    self._save_image(patch, os.path.join(src_patches_save_dir, f'src_{x}_{y}.png'))
                    self._save_mask(mask, os.path.join(predict_patches_save_dir, f'predict_{x}_{y}.png'))
                    self.predict_visualizer.visualize_predict(
                        image, mask,
                        filename=os.path.join(visual_patches_save_dir, f'vis_{x}_{y}.png'),
                        add_legend=False
                    )
                batch = []
                coords = []

    def _create_folders(self, patches_save_dir):
        """
        Create directory structure for saving segmentation results.

        Creates a root directory and three subdirectories for organizing
        source patches, prediction masks, and visualization outputs.

        Args:
            patches_save_dir (str): Root directory path where subdirectories will be created.

        Returns:
            tuple: A tuple containing three directory paths:
                - src_patches_save_dir (str): Directory for source patch images
                - predict_patches_save_dir (str): Directory for prediction masks
                - visual_patches_save_dir (str): Directory for visualization images
        """
        patches_save_dir = os.path.abspath(patches_save_dir)
        if not os.path.exists(patches_save_dir):
            os.mkdir(patches_save_dir)
        src_patches_save_dir = os.path.join(patches_save_dir, 'source_patches')
        if not os.path.exists(src_patches_save_dir):
            os.mkdir(os.path.join(patches_save_dir, 'source_patches'))
        predict_patches_save_dir = os.path.join(patches_save_dir, 'predict_patches')
        if not os.path.exists(predict_patches_save_dir):
            os.mkdir(os.path.join(patches_save_dir, 'predict_patches'))
        visual_patches_save_dir = os.path.join(patches_save_dir, 'visual_patches')
        if not os.path.exists(visual_patches_save_dir):
            os.mkdir(os.path.join(patches_save_dir, 'visual_patches'))
        return src_patches_save_dir, predict_patches_save_dir, visual_patches_save_dir

    def _predict_batch(self, patch_batch: List[np.ndarray]) -> List[np.ndarray]:
        """
        Perform model inference on a batch of image patches.

        Preprocess patches, performs forward pass through the model,
        and post-processes the output masks.

        Args:
            patch_batch (List[np.ndarray]): List of image patches as numpy arrays.
                Each patch should have shape (H, W, C) with values in range [0, 255].

        Returns:
            List[np.ndarray]: List of post-processed segmentation masks. Each mask
                has shape (H, W) with class indices as values.

        Note:
            - Model is in inference mode (no gradients computed).
            - Patches are normalized to [0, 1] range before inference.
        """
        patch_tensors = [self._preprocess_patch(p) for p in patch_batch]
        batch_tensor = torch.stack(patch_tensors).to(self.device).squeeze()
        if len(batch_tensor.shape) == 3:
            batch_tensor = batch_tensor.unsqueeze(0)
        with torch.no_grad():
            masks_batch = self.model(batch_tensor)
        masks_batch_np = masks_batch.cpu().numpy()
        processed_masks = [self._postprocess_mask(mask) for mask in masks_batch_np]
        return processed_masks

    def _preprocess_patch(self, patch):
        """
        Preprocess an image patch for model inference.

        Performs the following transformations:
        1. Transposes from HWC to CHW format
        2. Converts numpy array to PyTorch tensor
        3. Normalizes pixel values from [0, 255] to [0, 1]

        Args:
            patch (np.ndarray): Input image patch with shape (H, W, C) and
                dtype uint8, values in range [0, 255].

        Returns:
            torch.Tensor: Preprocessed patch tensor with shape (1, C, H, W) and
                values in range [0, 1] (float32).
        """
        patch = patch.transpose(2, 0, 1)  # CHW
        patch_tensor = torch.from_numpy(patch).unsqueeze(0).float() / 255.0
        return patch_tensor

    def _postprocess_mask(self, mask):
        """
        Post-process raw model output into a segmentation mask.

        Handles multiple mask formats from the model output:
        - Multi-channel probability maps: selects class with highest probability
        - Single-channel masks: converts to uint8

        Args:
            mask (np.ndarray): Raw model output mask. Can have shape:
                - (C, H, W): Channel-first format with class probabilities
                - (H, W, C): Channel-last format with class probabilities
                - (H, W): Single-channel format

        Returns:
            np.ndarray: Post-processed mask with shape (H, W) and dtype uint8.
                Values represent class indices.

        Raises:
            ValueError: If mask has unexpected number of dimensions or shape.
        """
        if mask.ndim == 3:
            if mask.shape[0] in (1, 3, 4, 5, 6) and mask.shape[0] < mask.shape[-1]:
                # (C, H, W)
                mask = np.argmax(mask, axis=0)
            else:
                # (H, W, C)
                mask = np.argmax(mask, axis=-1)
        elif mask.ndim == 2:
            mask = mask.astype(np.uint8)
        else:
            raise ValueError(f'Unexpected mask shape: {mask.shape}')
        return mask

    def _save_image(self, image, path):
        """
        Save an image patch to disk.

        Args:
            image (np.ndarray): Image array with shape (H, W, C) and values in
                range [0, 255].
            path (str): File path where the image will be saved (PNG format).

        Returns:
            None
        """
        image = Image.fromarray(image)
        image.save(path)

    def _save_mask(self, mask, path):
        """
        Save a segmentation mask to disk.

        Converts the mask to uint8 grayscale format and saves as PNG.

        Args:
            mask (np.ndarray): Segmentation mask with shape (H, W) and any numeric dtype.
            path (str): File path where the mask will be saved (PNG format).

        Returns:
            None
        """
        mask_uint8 = mask.astype(np.uint8)
        img = Image.fromarray(mask_uint8, mode='L')
        img.save(path)
