"""
Image Patch Iterator Module

This module provides abstract and concrete implementations for iterating over image patches
from various image formats. It supports standard image formats (loaded entirely into memory)
and large Whole Slide Images (WSI) that require memory-efficient streaming approaches.

The module uses the albumentations library for optional image transformations and openslide
for efficient handling of WSI formats commonly used in medical imaging.

Key Classes:
    - AbstractImageIterator: Base abstract class defining the interface for image iterators
    - StandardImageIterator: Implementation for standard image formats
    - WholeSlideImageIterator: Implementation for large Whole Slide Images

Example:
    Standard image iteration:
        with StandardImageIterator('image.jpg', patch_size=512) as iterator:
            for patch, (x, y) in iterator.get_patches():
                process_patch(patch)

    WSI iteration:
        with WholeSlideImageIterator(file_path='slide.svs', patch_size=512) as iterator:
            for patch, (x, y) in iterator.get_patches():
                process_patch(patch)
"""
import os
from abc import ABC, abstractmethod
from typing import Optional

import albumentations
import numpy as np
import openslide
from PIL import Image


class AbstractImageIterator(ABC):
    """
        Abstract base class for image patch iterators.

        Defines the interface for extracting overlapping or non-overlapping patches from images
        of various formats. Supports optional image transformations via albumentations.

        Attributes:
            width (int): Image width in pixels.
            height (int): Image height in pixels.
            patch_size (int): Size of square patches to extract (patch_size x patch_size).
            stride (int): Step size for moving the patch window. Defaults to patch_size (no overlap).
            transforms (Optional[albumentations.Compose]): Optional augmentation pipeline to apply to patches.

        Args:
            file_path (str): Path to the image file. Must exist or FileNotFoundError is raised.
            patch_size (int): Size of the square patches to extract.
            stride (Optional[int]): Stride/step for patch extraction. Defaults to patch_size.
            transforms (Optional[albumentations.Compose]): Optional image transformation pipeline.
            *args: Additional positional arguments for subclass implementations.
            **kwargs: Additional keyword arguments for subclass implementations.

        Raises:
            FileNotFoundError: If the specified file_path does not exist.
    """
    def __init__(
            self,
            file_path: str,
            patch_size: int,
            stride: Optional[int] = None,
            transforms: Optional[albumentations.Compose] = None,
            *args, **kwargs
    ):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        self.width, self.height = self.get_dimensions()
        self.patch_size = patch_size
        if stride is None:
            stride = patch_size
        self.stride = stride
        self.transforms = transforms

    @abstractmethod
    def get_dimensions(self):
        """
            Retrieve the dimensions of the image.

            Returns:
                tuple[int, int]: Image dimensions as (width, height) in pixels.
        """
        pass

    @abstractmethod
    def get_patches(self):
        """
        Generator method for extracting image patches.

        Yield patches and their coordinates as the iterator traverses the image.
        Subclasses must implement the specific extraction logic for their image format.

        Yields:
            tuple: A tuple containing:
                - patch (np.ndarray): The extracted patch as a numpy array (height, width, channels).
                - (x, y) (tuple[int, int]): The top-left coordinates of the patch in the original image.
        """
        pass

    def close(self):
        """
        Optional cleanup method to release resources (e.g., close file handles).

        Subclasses should override this method if they need to perform cleanup operations.
        This method is automatically called when using the iterator as a context manager.
        """
        pass

    def __enter__(self):
        """
        Context manager entry point. Returns the iterator instance.

        Returns:
            AbstractImageIterator: The iterator instance for use in a 'with' statement.
        """
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Context manager exit point. Ensures resources are properly cleaned up.

        Args:
            exc_type: Exception type if an exception occurred.
            exc_val: Exception value if an exception occurred.
            exc_tb: Exception traceback if an exception occurred.
        """
        self.close()


class StandardImageIterator(AbstractImageIterator):
    """
    Image iterator for standard image formats loaded entirely into memory.

    Support formats compatible with PIL (JPEG, PNG, BMP, etc.) that can be
    completely loaded into RAM. Provides efficient patch extraction for smaller images.

    Attributes:
        image (PIL.Image.Image): The loaded image object.
        width (int): Image width in pixels.
        height (int): Image height in pixels.
        patch_size (int): Size of square patches to extract.
        stride (int): Step size for moving the patch window.
        transforms (Optional[albumentations.Compose]): Optional augmentation pipeline.

    Args:
        file_path (str): Path to the image file. Must be in a format supported by PIL.
        patch_size (int): Size of the square patches to extract.
        *args: Additional positional arguments passed to parent class.
        **kwargs: Additional keyword arguments passed to parent class.

    Example:
        >>> with StandardImageIterator('photo.jpg', patch_size=512, stride=128) as iterator:
        ...     for patch, (x, y) in iterator.get_patches():
        ...         print(f"Patch at ({x}, {y}), shape: {patch.shape}")
    """
    def __init__(self, file_path: str, patch_size: int, *args, **kwargs):
        self.image = Image.open(file_path)
        super().__init__(file_path, patch_size, *args, **kwargs)

    def get_dimensions(self) -> tuple[int, int]:
        """
        Retrieve the dimensions of the loaded image.

        Returns:
            tuple[int, int]: Image dimensions as (width, height) in pixels.
        """
        return self.image.size

    def get_patches(self):
        """
        Generator for extracting patches from a standard image.

        Extracts square patches by iterating over the image with the specified stride.
        Convert patches to RGB (discarding alpha channels if present) and applies
        optional transformations before yielding.

        Yields:
            tuple: A tuple containing:
                - patch (np.ndarray): RGB patch array of shape (patch_size, patch_size, 3).
                - (x, y) (tuple[int, int]): Top-left coordinates of the patch.
        """
        for y in range(0, self.height, self.stride):
            for x in range(0, self.width, self.stride):
                # Координаты для вырезания патча
                box = (x, y, x + self.patch_size, y + self.patch_size)
                patch = self.image.crop(box)
                # TODO заменить черные пиксели белыми (?) после кропа боковых
                patch = np.array(patch)[:, :, :3]
                if self.transforms:
                    patch = self.transforms(image=patch)['image']
                yield patch, (x, y)

    def close(self):
        """
        Clean up resources by closing the image file.
        """
        if hasattr(self, 'image') and self.image:
            self.image.close()


class WholeSlideImageIterator(AbstractImageIterator):
    """
    Image iterator for large Whole Slide Images (WSI) using memory-efficient streaming.

    Designed for medical imaging formats (SVS, TIFF, etc.) that are too large to load
    entirely into memory. Uses the openslide library for efficient region-based reading
    at specified magnification levels.

    Attributes:
        slide (openslide.OpenSlide): The openslide slide object.
        level (int): Magnification level to read from (0 = highest resolution).
        width (int): Image width in pixels at the specified level.
        height (int): Image height in pixels at the specified level.
        patch_size (int): Size of square patches to extract.
        stride (int): Step size for moving the patch window.
        transforms (Optional[albumentations.Compose]): Optional augmentation pipeline.

    Args:
        file_path (str): Path to the WSI file (e.g., SVS, TIFF).
        patch_size (int): Size of the square patches to extract.
        stride (Optional[int]): Stride/step for patch extraction. Defaults to patch_size.
        level (int): Magnification level to read from. Defaults to 0 (highest resolution).
        transforms (Optional[albumentations.Compose]): Optional image transformation pipeline.

    Example:
        >>> with WholeSlideImageIterator(file_path='pathology_slide.svs', patch_size=256, level=0) as iterator:
        ...     for patch, (x, y) in iterator.get_patches():
        ...         print(f"Patch at ({x}, {y})")

    Note:
        The method currently has a TODO to add macro region checking for improved efficiency.
    """
    def __init__(
            self, *,
            file_path: str,
            patch_size: int, stride: Optional[int] = None, level: int = 0,
            transforms: Optional[albumentations.Compose] = None,
    ):
        self.level = level
        self.slide = openslide.OpenSlide(file_path)
        super().__init__(file_path, patch_size, stride, transforms)

    def get_dimensions(self) -> tuple[int, int]:
        """
        Retrieve the dimensions of the slide at the specified magnification level.

        Returns:
            tuple[int, int]: Slide dimensions as (width, height) in pixels at the selected level.
        """
        return self.slide.level_dimensions[0]

    def get_patches(self):
        """
        Generator for extracting patches from a Whole Slide Image.

        Reads patches from the slide at the specified magnification level using openslide.
        Ensures patches are in RGB format and applies optional transformations.

        Note:
            TODO: Implement macro region checking to avoid reading empty regions.

        Yields:
            tuple: A tuple containing:
                - patch (np.ndarray): RGB patch array of shape (patch_size, patch_size, 3).
                - (x, y) (tuple[int, int]): Top-left coordinates of the patch in slide coordinates.
        """
        # TODO add macro region check
        for y in range(0, self.height, self.stride):
            for x in range(0, self.width, self.stride):
                patch = self.slide.read_region((x, y), self.level, (self.patch_size, self.patch_size))
                patch = patch.convert("RGB")
                patch = np.array(patch)
                if self.transforms:
                    patch = self.transforms(image=patch)['image']
                yield patch, (x, y)

    def close(self):
        """
        Clean up resources by closing the slide file.
        """
        if hasattr(self, 'slide') and self.slide:
            self.slide.close()
