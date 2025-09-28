import os
from typing import Optional, Union, List

import numpy as np
import streamlit as st

from segmentation.pipeline import WSISegmentationPipeline


class WSISegmentationStreamlitPipeline(WSISegmentationPipeline):
    def end_to_end_segment(
            self,
            image_path: str,
            mask_save_path: Optional[str] = None,
    ) -> Union[np.ndarray, List[np.ndarray]]:
        pass

    def patched_segment(self, patches_save_dir: str = None):
        """

        Args:
            image_path:
            image:
            patches_save_dir:

        Returns:

        """
        predict_patches_save_dir, visual_patches_save_dir = self.__create_folders(patches_save_dir)
        batch = []
        coords = []
        i = 0
        total = 15 # self.data_processor.width // self.data_processor.patch_size \
        # * self.data_processor.height // self.data_processor.patch_size
        progress_bar_placeholder = st.empty()
        progress_bar = progress_bar_placeholder.progress(value=0.0, text=f'Segmentation...')
        for patch, (x, y) in self.data_processor.get_patches():
            i += 1
            progress_value = i / total
            if patch.std() < 10:
                progress_bar.progress(value=progress_value, text=f'Segmentation...')
                continue
            batch.append(patch)
            coords.append((x, y))
            if len(batch) == self.batch_size:
                masks = self._predict_batch(batch)
                progress_bar.progress(value=progress_value, text=f'Segmentation...')
                for image, mask, (x_, y_) in zip(batch, masks, coords):
                    self._save_mask(mask, os.path.join(predict_patches_save_dir, f'predict_{x_}_{y_}.jpg'))
                    self.predict_visualizer.visualize_segmentation(
                        image, mask,
                        filename=os.path.join(visual_patches_save_dir, f'vis_{x_}_{y_}.jpg'),
                        add_legend=False
                    )
                batch = []
                coords = []
        progress_bar_placeholder.empty()

    def __create_folders(self, patches_save_dir):
        patches_save_dir = os.path.abspath(patches_save_dir)
        if not os.path.exists(patches_save_dir):
            os.mkdir(patches_save_dir)
        predict_patches_save_dir = os.path.join(patches_save_dir, 'predict', 'patches')
        if not os.path.exists(predict_patches_save_dir):
            os.mkdir(os.path.join(patches_save_dir, 'predict'))
            os.mkdir(os.path.join(patches_save_dir, 'predict', 'patches'))
        visual_patches_save_dir = os.path.join(patches_save_dir, 'visual', 'patches')
        if not os.path.exists(visual_patches_save_dir):
            os.mkdir(os.path.join(patches_save_dir, 'visual'))
            os.mkdir(os.path.join(patches_save_dir, 'visual', 'patches'))
        return predict_patches_save_dir, visual_patches_save_dir
