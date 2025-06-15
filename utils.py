"""Utility components for web application."""
from functools import lru_cache

import numpy as np
import torch
from scipy import ndimage
from PIL import Image
import matplotlib.pyplot as plt

from typing import Dict, Tuple
from enum import Enum


class Color(Enum):
    TRANSPARENT = (0, 0, 0, 256)
    RED = (255, 0, 0, 128)
    GREEN = (0, 255, 0, 128)
    BLUE = (0, 0, 255, 128)
    YELLOW = (255, 255, 0, 128)
    MAGENTA = (255, 0, 255, 128)
    CYAN = (0, 255, 255, 128)
    BLACK = (0, 0, 0, 128)


class ColorManager:
    """
    Класс для управления цветами и их соответствием типам клеток.
    """
    def __init__(self):
        self.idx2label = {
            0: '_background_',
            1: 'Безъядерные клетки',
            2: 'Нормальные клетки',
            3: 'Жировые клетки',
        }
        self.colors = [Color.TRANSPARENT, Color.RED, Color.GREEN, Color.BLUE,
                       Color.YELLOW, Color.MAGENTA, Color.CYAN, Color.BLACK]

    @property
    def cell_groups(self):
        return [group for idx, group in list(self.idx2label.items())[1:]]

    def __getitem__(self, index: int) -> Tuple[Tuple[int, int, int, int], str]:
        """
        Возвращает цвет и метку класса по индексу.

        Args:
            index: Индекс цвета.

        Returns:
            Tuple[Tuple[int, int, int, int], str]: Кортеж из цвета (RGBA) и метки класса.

        Raises:
            IndexError: Если индекс вне допустимого диапазона.
        """
        if 0 <= index < len(self.colors):
            return self.colors[index], self.idx2label[index]
        else:
            raise IndexError(f"Индекс {index} вне диапазона допустимых значений.")

    def get_color_by_label(self, label: str) -> Tuple[int, int, int, int]:
        """
        Возвращает цвет по метке класса.

        Args:
            label: Метка класса.

        Returns:
            Tuple[int, int, int, int]: Цвет (RGBA).

        Raises:
            KeyError: Если метка класса не найдена.
        """
        for idx, lbl in self.idx2label.items():
            if lbl == label:
                return self.colors[idx].value
        raise KeyError(f"Метка класса '{label}' не найдена.")


def generate_color_circle(color: str):
    html_code = f"""
<head>
    <style>
        .circle-1 {{
            padding: 2px 11px;
            border-radius: 100%;
            background-color: #ff0000; /* red */
        }}
        .circle-2 {{
            padding: 2px 11px;
            border-radius: 100%;
            background-color: #00ff00; /* green */
        }}
        .circle-3 {{
            padding: 2px 11px;
            border-radius: 100%;
            background-color: #0000ff; /* blue */
        }}
        .circle-4 {{
            padding: 2px 11px;
            border-radius: 100%;
            background-color: #ffff00; /* yellow */
        }}
        .circle-5 {{
            padding: 2px 11px;
            border-radius: 100%;
            background-color: #ff00ff; /* magenta */
        }}
        .circle-6 {{
            padding: 2px 11px;
            border-radius: 100%;
            background-color: #00ffff; /* cyan */
        }}
        .circle-7 {{
            padding: 2px 11px;
            border-radius: 100%;
            background-color: #000; /* black */ 
        }}
    </style>
</head>
<body>
    <span class="circle-{color}"></span>
</body>
</html>"""
    return html_code


def buffer_to_pil(buffer):
    image = Image.open(buffer).convert('RGB')
    return image


def pil_to_np(pil_image: Image) -> np.ndarray:
    return np.array(pil_image)


def extract_layer(matrix, label):
    layer_mask = np.isin(matrix, [label])
    res_matrix = np.zeros_like(matrix)
    res_matrix[layer_mask] = matrix[layer_mask]
    return res_matrix


def compute_morphometry(mask) -> Dict[str, int]:
    """Computes number of cells of every type in mask."""
    color_manager = ColorManager()
    counts = {}
    for idx, label in color_manager.idx2label.items():
        if idx == 0:
            # ignore background
            continue
        label_mask = extract_layer(mask, idx)
        _, num_cells = ndimage.label(label_mask)
        counts[label] = num_cells
    return counts


def blend_image_mask(image: Image, mask: Image) -> Image:
    blended = Image.blend(image.convert('RGBA'), mask.convert('RGBA'), 0.3)
    return blended


def plot_segmented_mask(image, mask, *, dpi=800, filename='predict.png', show=True,
                        add_legend=True):
    class_names = [
        'Фон',
        'Безъядерные клетки',
        'Нормальные клетки',
        'Клетки с жировым \nперерождением',
    ]

    class_colors = {
        0: (0.0, 0.0, 0.0),  # черный – фон
        1: (0.90, 0.10, 0.14),  # ярко-красный
        2: (0.12, 0.25, 0.89),  # чисто-синий
        3: (0.55, 0.02, 0.82),  # насыщенно-фиолетовый
    }
    color_mask = colorify_mask(mask, class_colors)
    h, w = round(image.shape[0] / 1e3), round(image.shape[1] / 1e3)
    fig, ax = plt.subplots(1, 1, figsize=(w, h), gridspec_kw={'wspace': 0.05, 'hspace': 0.05})
    ax.imshow(image)
    ax.imshow(color_mask, alpha=0.6)
    ax.axis('off')

    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', label=class_names[i],
                   markerfacecolor=class_colors[i], markersize=15)
        for i in range(1, len(class_names))
    ]
    if add_legend:
        fig.legend(handles=legend_elements, loc='lower center', ncol=1, bbox_to_anchor=(0.5, -0.0), fontsize=6)
    plt.savefig(filename, dpi=dpi)
    if show:
        plt.show()
    else:
        plt.close()


def colorify_mask(mask, class_colors):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 4))
    for idx, color in class_colors.items():
        m = mask == idx
        color_mask[m, :3] = color
        color_mask[m, 3] = 0 if idx == 0 else 1
    return color_mask


@lru_cache(maxsize=1)
def load_model(path: str, device='cpu'):
    model = torch.jit.load(
        path,
        map_location=device
    )
    return model