import os
from abc import ABC, abstractmethod

import albumentations
import numpy as np
import openslide
import torch
from PIL import Image
from typing import Optional


class AbstractImageProcessor(ABC):
    def __init__(
            self,
            file_path: str,
            patch_size: int, stride: Optional[int] = None,
            transforms: Optional[albumentations.Compose] = None,
            *args, **kwargs
    ):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        self.file_path = file_path
        self.width, self.height = self._get_dimensions()
        self.patch_size = patch_size
        if stride is None:
            stride = patch_size
        self.stride = stride
        self.transforms = transforms

    @abstractmethod
    def _get_dimensions(self):
        pass

    @abstractmethod
    def get_patches(self):
        pass

    def close(self):
        """
        Опциональный метод для освобождения ресурсов (например, закрытия файла).
        """
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class StandardImageProcessor(AbstractImageProcessor):
    """
    Реализация процессора для стандартных форматов изображений,
    которые можно загрузить в память целиком.
    """
    def _get_dimensions(self) -> tuple[int, int]:
        self.image = Image.open(self.file_path)
        return self.image.size

    def get_patches(self):
        for y in range(0, self.height, self.stride):
            for x in range(0, self.width, self.stride):
                # Координаты для вырезания патча
                box = (x, y, x + self.patch_size, y + self.patch_size)
                patch = self.image.crop(box)
                patch = torch.from_numpy(np.array(patch))
                if self.transforms:
                    patch = self.transforms(image=patch)['image']
                yield patch, (x, y)

    def close(self):
        if hasattr(self, 'image') and self.image:
            self.image.close()


class WholeSlideImageProcessor(AbstractImageProcessor):
    """
    Реализация процессора для больших 'Whole Slide Images'.
    Использует openslide для эффективной работы с памятью.
    """
    def __init__(
            self, *,
            file_path: str,
            patch_size: int, stride: Optional[int] = None, level: int = 0,
            transforms: Optional[albumentations.Compose] = None,
    ):
        self.level = level
        super().__init__(file_path, patch_size, stride, transforms)

    def _get_dimensions(self) -> tuple[int, int]:
        self.slide = openslide.OpenSlide(self.file_path)
        return self.slide.level_dimensions[0]

    def get_patches(self):
        for y in range(0, self.height, self.stride):
            for x in range(0, self.width, self.stride):
                # openslide считывает регион, не загружая весь файл
                # read_region(location, level, size)
                patch = self.slide.read_region((x, y), self.level, (self.patch_size, self.patch_size))
                # read_region возвращает RGBA, конвертируем в RGB для совместимости
                patch = patch.convert("RGB")
                patch = np.array(patch)
                if self.transforms:
                    patch = self.transforms(image=patch)['image']
                yield patch, (x, y)

    def close(self):
        if hasattr(self, 'slide') and self.slide:
            self.slide.close()


if __name__ == '__main__':
    path_to_wsi = os.path.abspath(r"E:\Данные\33352-17.tif")
    wsi_patch_processor = WholeSlideImageProcessor(file_path=path_to_wsi, patch_size=512)
    print(wsi_patch_processor._get_dimensions()[0] // 512 * wsi_patch_processor._get_dimensions()[1] // 512)
