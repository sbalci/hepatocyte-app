from typing import Tuple, Dict, List

import numpy as np
from matplotlib import pyplot as plt


class PredictVisualizer:
    def __init__(
            self,
            class_colors: Dict[int, Tuple[float, float, float]],
            class_names: List[str]
    ):
        assert len(class_names) == len(class_colors), \
            'class_names and class_colors have to be same size'
        self.class_colors = class_colors
        self.class_names = class_names

    def visualize_segmentation(self, image, mask, *, filename='predict.png', add_legend=True, **kwargs):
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
            dpi=kwargs.get('dpi', 800), bbox_inches='tight',
            pad_inches=kwargs.get('pad_inches', 0)
        )
        plt.close()

    def __colorify_mask(self, mask):
        h, w = mask.shape
        color_mask = np.zeros((h, w, 4))
        for idx, color in self.class_colors.items():
            m = mask == idx
            color_mask[m, :3] = color
            color_mask[m, 3] = 0 if idx == 0 else 1
        return color_mask


if __name__ == '__main__':
    class_names = [
        'background',
        'Non nuclear cells',
        'Normal cells',
        'Steatosis',
    ]
    class_colors = {
        0: (0.0, 0.0, 0.0),  # фон
        1: (0.8, 0.2, 0.2),  # красный
        2: (0.3, 0.7, 0.3),  # зелёный
        3: (1.0, 0.9, 0.3),  # желтый
    }
