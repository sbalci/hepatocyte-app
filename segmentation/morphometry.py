import argparse
import os
from typing import List, Dict, Union

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import albumentations as A
from scipy import ndimage
from tqdm import tqdm


def fill_holes_closing(binary_mask: np.ndarray, kernel_size: int = 25) -> np.ndarray:
    """
    Заполняет дырки в бинарной маске с помощью морфологической операции закрытия.

    :param binary_mask: Входная бинарная маска (значения 0 или 255). Должна быть одноканальной.
    :param kernel_size: Размер ядра для морфологической операции.
                        Нечетное число. Чем больше ядро, тем большие дыры будут заполнены.
    :return: Маска с заполненными дырами.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    filled_mask = cv2.morphologyEx(binary_mask.astype('uint8'), cv2.MORPH_CLOSE, kernel)
    return filled_mask


class MorphometryCalculator:
    """Utility class to compute morphometry statistics from results of segmentation module"""
    def __init__(self, idx2class: Dict[int, str]):
        self.idx2class = idx2class

    def compute_morphometry(self, image_dir: str, mask_dir: str, report_path: str = None):
        """Main method to compute morphometry statistics.

        Args:
            image_dir (str) - directory with tissue output.
            mask_dir (str) - directory with segmented masks.
            report_path (str) - path to .xlsx file with morphometry statistics.
        """
        if not (os.path.exists(image_dir) and os.path.exists(mask_dir)):
            raise FileNotFoundError('No such directory')
        tissue_area = self.compute_tissue_area(image_dir)
        classes_area = self.compute_class_area(mask_dir, list(self.idx2class.keys()))
        percentages = {idx: value / tissue_area for idx, value in classes_area.items()}
        named_percentages = {self.idx2class[idx]: {'Area, %': round(percent, 2) * 100} for idx, percent in percentages.items()}
        cell_count = self.compute_cells_number(mask_dir)
        result = {}
        for class_name in self.idx2class.values():
            result[class_name] = cell_count[class_name] | named_percentages[class_name]
        self.to_excel(result, report_path)

    def compute_cells_number(
            self,
            mask_dir: str,
    ) -> Dict[str, Dict[str, float]]:
        """Computes number of cells of every type in mask."""
        paths = [os.path.join(mask_dir, file) for file in os.listdir(mask_dir)]
        cell_counts = {label: 0 for idx, label in self.idx2class.items() if idx != 0}
        for path in tqdm(paths):
            mask = np.array(Image.open(path))
            for idx, label in self.idx2class.items():
                if idx == 0:
                    continue
                label_mask = self.__extract_layer(mask, idx)
                _, num_cells = ndimage.label(label_mask)
                cell_counts[label] += num_cells
        total_cells = sum(cell_counts.values())
        cell_count = {}
        for label, count in cell_counts.items():
            percent = round(100.0 * count / total_cells if total_cells > 0 else 0.0)
            cell_count[label] = {"Cells, number": int(count), "Cells, %": percent}
        return cell_count

    def _to_numpy_mask(self, mask_item):
        if isinstance(mask_item, str):
            return np.array(Image.open(mask_item))
        elif isinstance(mask_item, Image.Image):
            return np.array(mask_item)
        elif isinstance(mask_item, np.ndarray):
            return mask_item
        else:
            raise TypeError(
                "Mask items must be a path to an image (str), a PIL.Image.Image instance, or a numpy.ndarray, "
                f"but got type {type(mask_item).__name__}."
            )

    def __extract_layer(self, mask, idx):
        layer_mask = np.isin(mask, [idx])
        res_matrix = np.zeros_like(mask)
        res_matrix[layer_mask] = mask[layer_mask]
        return res_matrix

    def compute_tissue_area(self, path: str):
        paths = [os.path.join(path, file) for file in os.listdir(path)]
        to_gray_tfs = A.Compose([A.ToGray(num_output_channels=1, method='weighted_average', p=1)])
        total_tissue_area = 0
        for path in tqdm(paths):
            patch = to_gray_tfs(image=np.array(Image.open(path))[:, :, :3])
            patch = patch['image']
            tissue = np.where(patch > 220, 0, 1)
            processed_tissue = fill_holes_closing(tissue, kernel_size=50)
            total_tissue_area += (processed_tissue == 1).sum()
        return int(total_tissue_area)

    def compute_class_area(self, path: str, class_indexes: List[int]):
        paths = [os.path.join(path, file) for file in os.listdir(path)]
        stats = {idx: 0 for idx in class_indexes}
        for path in tqdm(paths):
            mask = np.array(Image.open(path))
            for idx in class_indexes:
                stats[idx] += int(np.where(mask == idx, 1, 0).sum())
        return stats

    def to_excel(self, data: Dict[str, float], path: str):
        df = pd.DataFrame(data).T
        df = df.astype(int)
        df.to_excel(path)


def main():
    parser = argparse.ArgumentParser(description='Compute morphometry.')
    parser.add_argument('--image-dir', type=str)
    parser.add_argument('--mask-dir', type=str)
    parser.add_argument('--report-path', type=str)
    args = parser.parse_args()
    index_name_mapping = {1: 'Non nuclear cells', 2: 'Normal cells', 3: 'Steatosis', 4: 'Mesenchymal cells'}
    mc = MorphometryCalculator(index_name_mapping)
    mc.compute_morphometry(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        report_path=args.report_path
    )


if __name__ == '__main__':
    main()