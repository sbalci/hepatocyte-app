import argparse
import os
from typing import Optional, Union, List

import albumentations as A
import numpy as np
import streamlit as st
import torch
from PIL import Image
from tqdm import tqdm

from data_processor import AbstractImageProcessor, WholeSlideImageProcessor
from visualizer import PredictVisualizer


class WSISegmentationPipeline:
    """Class for end-to-end WSI segmentation.

    Attributes:
        model (torch.nn.Module) - image segmentation model.
        patch_size (int) - patch size.
    """
    def __init__(
            self,
            model: torch.nn.Module,
            data_processor: AbstractImageProcessor, predict_visualizer: PredictVisualizer,
            device: str = 'cpu'):
        self.model = model
        self.data_processor = data_processor
        self.predict_visualizer = predict_visualizer
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()

    def end_to_end_segment(
            self,
            image_path: str,
            mask_save_path: Optional[str] = None,
    ) -> Union[np.ndarray, List[np.ndarray]]:
        """Main method for end-to-end image segmentation.

        Args:
            image_path:
            mask_save_path (str) - path to save segmented image mask.

        Returns:
            mask_full (np.ndarray) - resulting mask.
        """
        raise NotImplementedError

    def patched_segment(self, patches_save_dir: Optional[str] = None, save_mask: bool = False):
        """

        Args:
            image_path:
            image:
            patches_save_dir:

        Returns:

        """
        if not os.path.exists(patches_save_dir):
            os.mkdir(patches_save_dir)
        for patch, (x, y) in tqdm(self.data_processor.get_patches()):
            if patch.std() < 15:
                continue
            mask = self._segment_patch(patch)
            if save_mask:
                self._save_mask(mask, os.path.join(patches_save_dir, f"predict_{x}_{y}.jpg"))
            self.predict_visualizer.visualize_segmentation(
                patch, mask,
                filename=os.path.join(patches_save_dir, f"viz_{x}_{y}.jpg"),
                add_legend=False)

    def _segment_patches(self, patches):
        masks = []
        for patch in tqdm(patches):
            mask = self._segment_patch(patch)
            masks.append(mask)
        return masks

    def _segment_patch(self, patch: np.ndarray):
        if patch.std() > 15:
            # Patch contains
            patch_tensor = self._preprocess_patch(patch)
            with torch.no_grad():
                mask = self.model(patch_tensor)
                mask = mask.squeeze(0).cpu().numpy()  # (C, H, W) or (H, W, C)
            return self._postprocess_mask(mask)
        else:
            return np.zeros((self.data_processor.patch_size, self.data_processor.patch_size), dtype=np.uint8)

    def _preprocess_patch(self, patch):
        patch = patch.transpose(2, 0, 1)  # CHW
        patch_tensor = torch.from_numpy(patch).unsqueeze(0).float() / 255.0
        return patch_tensor

    def _postprocess_mask(self, mask):
        # Ожидается, что mask либо (C, H, W) либо (H, W, C)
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

    def _assemble_mask(
            self,
            masks: List[np.ndarray], positions, orig_shape, padded_shape):
        ph, pw = self.patch_size, self.patch_size
        padded_h, padded_w = padded_shape
        mask_full = np.zeros((padded_h, padded_w), dtype=np.uint8)
        for mask, (y, x) in zip(masks, positions):
            mask_full[y:y + ph, x:x + pw] = mask
        h, w = orig_shape
        return mask_full[:h, :w]

    def _save_mask(self, mask, path):
        mask_uint8 = mask.astype(np.uint8)
        img = Image.fromarray(mask_uint8, mode='L')
        img.save(path)


class WSISegmentationStreamlitPipeline(WSISegmentationPipeline):
    def _segment_patches(self, patches):
        masks = []
        progress = st.progress(value=0, text=f'Сегментировано: 0%')
        for i, patch in enumerate(patches):
            mask = self._segment_patch(patch)
            masks.append(mask)
            progress.progress(value=i/len(patches), text=f'Сегментировано: {int(100*i/len(patches))}%')
        progress.progress(value=100, text=f'Сегментировано: 100%')
        return masks


def main():
    parser = argparse.ArgumentParser(description='WSI Segmentation Pipeline')
    parser.add_argument('--wsi-path', type=str)
    parser.add_argument('--save-path', type=str)
    args = parser.parse_args()
    # Init model
    model_path = r"C:\Users\melik\PycharmProjects\hepatocyte-train\weights\segformer-mit_b5-jit.pth"
    seg_former = torch.jit.load(model_path, map_location='cpu')
    seg_former.eval()

    # Init data processor
    to_gray_transforms = A.Compose([A.ToGray(p=1.0, method="weighted_average")])
    wsi_processor = WholeSlideImageProcessor(
        file_path=args.wsi_path,
        patch_size=512,
        transforms=to_gray_transforms)
    # Init visualizer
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
    visualizer = PredictVisualizer(class_colors=class_colors, class_names=class_names)
    # Run pipeline
    pipe = WSISegmentationPipeline(
        model=seg_former,
        data_processor=wsi_processor,
        predict_visualizer=visualizer
    )
    pipe.patched_segment(
        patches_save_dir=args.save_path
    )


if __name__ == '__main__':
    main()
