import argparse
import os
from typing import List, Dict

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import albumentations as A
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
        named_percentages = {self.idx2class[idx]: percent for idx, percent in percentages.items()}
        self.to_excel(named_percentages, report_path)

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
        data['Total'] = sum(list(data.values()))
        df = pd.DataFrame(
            data={
                'Class': list(data.keys()),
                'Area, %': list(data.values())
            }
        )
        with pd.ExcelWriter(path) as writer:
            df.to_excel(writer)


def main():
    parser = argparse.ArgumentParser(description='Compute morphometry.')
    parser.add_argument('--image-dir', type=str)
    parser.add_argument('--mask-dir', type=str)
    parser.add_argument('--report-path', type=str)
    args = parser.parse_args()
    index_name_mapping = {1: 'Non nuclear cells', 2: 'Normal cells', 3: 'Steatosis'}
    mc = MorphometryCalculator(index_name_mapping)
    mc.compute_morphometry(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        report_path=args.report_path
    )


if __name__ == '__main__':
    # main()
    index_name_mapping = {1: 'Non nuclear cells', 2: 'Normal cells', 3: 'Steatosis'}
    mc = MorphometryCalculator(index_name_mapping)
    paths = [
        # ('E:\\Predict\\37426-23\\visual\\output', "E:\\Predict\\37426-23\\predict\\output", "E:\\Predict\\37426-23\\area_morphometry.xlsx"),
        # ('E:\\Predict\\5278-23\\visual\\output', "E:\\Predict\\5278-23\\predict\\output", "E:\\Predict\\5278-23\\area_morphometry.xlsx"),
        # ('E:\\Predict\\29129-23\\visual\\output', "E:\\Predict\\29129-23\\predict\\output", "E:\\Predict\\29129-23\\area_morphometry.xlsx"),
        # ('E:\\Predict\\32868-23\\visual\\output', "E:\\Predict\\32868-23\\predict\\output", "E:\\Predict\\32868-23\\area_morphometry.xlsx"),
        # ('E:\\Predict\\17420-23\\visual\\output', "E:\\Predict\\17420-23\\predict\\output", "E:\\Predict\\17420-23\\area_morphometry.xlsx"),

        ('E:\\Predict\\14022-23\\visual\\output', "E:\\Predict\\14022-23\\predict\\output", "E:\\Predict\\14022-23\\area_morphometry.xlsx"),
        ('E:\\Predict\\17560-23\\visual\\output', "E:\\Predict\\17560-23\\predict\\output", "E:\\Predict\\17560-23\\area_morphometry.xlsx"),
        ('E:\\Predict\\33353-17\\visual\\output', "E:\\Predict\\33353-17\\predict\\output", "E:\\Predict\\33353-17\\area_morphometry.xlsx"),
        ('E:\\Predict\\11783-23\\visual\\output', "E:\\Predict\\11783-23\\predict\\output", "E:\\Predict\\11783-23\\area_morphometry.xlsx"),
        ('E:\\Predict\\21293-23\\visual\\output', "E:\\Predict\\21293-23\\predict\\output", "E:\\Predict\\21293-23\\area_morphometry.xlsx"),
        ('E:\\Predict\\33352-17\\visual\\output', "E:\\Predict\\33352-17\\predict\\output", "E:\\Predict\\33352-17\\area_morphometry.xlsx"),
    ]
    for image_dir, mask_dir, report_path in paths:
        mc.compute_morphometry(
            image_dir=image_dir,
            mask_dir=mask_dir,
            report_path=report_path
        )