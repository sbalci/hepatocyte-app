import math
import os.path
from typing import Dict, Union
from enum import Enum

from PIL import Image
from scipy import ndimage
import pandas as pd
import numpy as np


class Color(Enum):
    TRANSPARENT = (0, 0, 0, 256)
    RED = (255, 0, 0, 128)
    GREEN = (0, 255, 0, 128)
    BLUE = (0, 0, 255, 128)
    YELLOW = (255, 255, 0, 128)
    MAGENTA = (255, 0, 255, 128)
    CYAN = (0, 255, 255, 128)
    BLACK = (0, 0, 0, 128)


class MorphometryCalculator:
    def __init__(self, idx2label: Dict):
        self.idx2label = idx2label
        self.colors = [Color.TRANSPARENT, Color.RED, Color.GREEN, Color.BLUE,
                       Color.YELLOW, Color.MAGENTA, Color.CYAN, Color.BLACK]

    def compute_morphometry(
            self,
            mask: Union[str, np.ndarray, Image.Image],
            export_results: bool = False,
            report_path: str = 'morphometry.xlsx') -> Dict[str, int]:
        """Computes number of cells of every type in mask."""
        if isinstance(mask, list):
            mask_list = mask
        else:
            mask_list = [mask]

        cell_counts = {}
        for idx, label in self.idx2label.items():
            if idx == 0:
                continue  # ignore background
            cell_counts[label] = 0

        for mask_item in mask_list:
            curr_mask = self._to_numpy_mask(mask_item)
            for idx, label in self.idx2label.items():
                if idx == 0:
                    continue
                label_mask = self.__extract_layer(curr_mask, idx)
                _, num_cells = ndimage.label(label_mask)
                cell_counts[label] += num_cells

        total_cells = sum(cell_counts.values())
        results = {}
        for label, count in cell_counts.items():
            percent = round(100.0 * count / total_cells if total_cells > 0 else 0.0)
            results[label] = {"Количество": int(count), "Процент": percent}

        if export_results:
            self.export_results(results, report_path)
        return results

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

    def export_results(self, stats: Dict[str, int], file_name: str):
        counts = [stat['Количество'] for stat in stats.values()]
        percents = [stat['Процент'] for stat in stats.values()]
        df = pd.DataFrame({'Класс': stats.keys(), 'Количество': counts, 'Процент': percents})
        df.to_excel(file_name, index=False)


if __name__ == '__main__':
    idx2label = {
        0: '_background_',
        1: 'Безъядерные клетки',
        2: 'Нормальные клетки',
        3: 'Жировые клетки',
    }
    folders = [
        'D:\\hepatocyte_test_data\\Старое\\10432_19_0',
        'D:\\hepatocyte_test_data\\Старое\\10432_19_1',
        'D:\\hepatocyte_test_data\\Старое\\10432_19_2',
        'D:\\hepatocyte_test_data\\Старое\\10432_19_4',
        'D:\\hepatocyte_test_data\\Старое\\10432_19_5',
        'D:\\hepatocyte_test_data\\Старое\\13504_18_0',
        'D:\\hepatocyte_test_data\\Старое\\13504_18_12',
        'D:\\hepatocyte_test_data\\Старое\\7939_20_310320201319_0',
        'D:\\hepatocyte_test_data\\Старое\\7939_20_310320201319_10',
        'D:\\hepatocyte_test_data\\Старое\\7939_20_310320201319_13',
        'D:\\hepatocyte_test_data\\Старое\\7939_20_310320201319_16',
        'D:\\hepatocyte_test_data\\Старое\\7939_20_310320201319_19_2',
        'D:\\hepatocyte_test_data\\Старое\\7939_20_310320201319_3',
        # 'D:\\hepatocyte_test_data\\Старое\\7939_20_310320201319_4',
        'D:\\hepatocyte_test_data\\Старое\\7939_20_310320201319_7',
        'D:\\hepatocyte_test_data\\Старое\\8681_20_140420201105_0',
        'D:\\hepatocyte_test_data\\Старое\\8681_20_140420201105_10',
        'D:\\hepatocyte_test_data\\Старое\\8681_20_140420201105_12',
        'D:\\hepatocyte_test_data\\Старое\\8681_20_140420201105_2',
        'D:\\hepatocyte_test_data\\Старое\\8681_20_140420201105_4',
        'D:\\hepatocyte_test_data\\Старое\\9213_20_140420201107_0',
        'D:\\hepatocyte_test_data\\Старое\\9213_20_140420201107_2',
        'D:\\hepatocyte_test_data\\Старое\\9213_20_140420201107_4',
        'D:\\hepatocyte_test_data\\Старое\\9213_20_140420201107_6'
    ]
    for folder in folders:
        try:
            mask = os.path.join(folder, 'predict.png')
            path_to_save = os.path.join(folder, 'morphometry.xlsx')  #r"D:\hepatocyte_test_data\Новое\120550-8112\morphometry.xlsx"
            morph_calculator = MorphometryCalculator(idx2label)
            morph_calculator.compute_morphometry(mask, export_results=True, report_path=path_to_save)
            print(f"success on {folder}")
        except:
            print(f"error on {folder}")