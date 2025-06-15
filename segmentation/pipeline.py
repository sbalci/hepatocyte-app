from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from utils import plot_segmented_mask
import streamlit as st
import os


class WSISegmentationPipeline:
    """Class for end-to-end WSI segmentation.

    Attributes:
        model (torch.nn.Module) - image segmentation model.
        patch_size (int) - patch size.
    """
    def __init__(self, model: torch.nn.Module, patch_size: int = 512, device: str = 'cpu'):
        self.model = model
        self.patch_size = patch_size
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()

    def segment(self, *,
                image_path: Optional[str] = None,
                image: Optional[np.ndarray] = None,
                mask_save_path: Optional[str] = None,
                return_as_pil: bool = False) -> Union[np.ndarray, Image.Image]:
        """Main method for end-to-end image segmentation.

        Args:
            image_path (str) - path to image to segment.
            image (PIL.Image) - image to segment.
            mask_save_path (str) - path to save segmented image mask.
            return_as_pil (bool) - return as PIL.Image if True, np.ndarray otherwise

        Returns:
            mask_full (np.ndarray) - resulting mask.
        """
        if image is None:
            image = self._load_image(image_path)
        patches, positions, padded_shape = self._extract_patches(image)
        mask_patches = self._segment_patches(patches)
        mask_full = self._assemble_mask(mask_patches, positions, image.shape[:2], padded_shape)
        if mask_save_path is not None:
            self._save_mask(mask_full, mask_save_path)
        if return_as_pil:
            return Image.fromarray(mask_full)
        return mask_full

    def _segment_patches(self, patches):
        masks = []
        for patch in tqdm(patches):
            mask = self._process_patch(patch)
            masks.append(mask)
        return masks

    def _load_image(self, image_path):
        img = Image.open(image_path).convert('RGB')
        return np.array(img)

    def _extract_patches(self, image):
        h, w, c = image.shape
        ph, pw = self.patch_size, self.patch_size
        padded_h = ((h + ph - 1) // ph) * ph
        padded_w = ((w + pw - 1) // pw) * pw

        # Padding if needed
        pad = ((0, padded_h - h), (0, padded_w - w), (0, 0))
        image_padded = np.pad(image, pad, mode='constant')

        patches = []
        positions = []
        for y in range(0, padded_h, ph):
            for x in range(0, padded_w, pw):
                patch = image_padded[y:y + ph, x:x + pw, :]
                patches.append(patch)
                positions.append((y, x))
        return patches, positions, (padded_h, padded_w)

    def _process_patch(self, patch):
        if patch.std() > 15:
            patch_tensor = self._preprocess_patch(patch)
            with torch.no_grad():
                mask = self.model(patch_tensor)
                mask = mask.squeeze(0).cpu().numpy()  # (C, H, W) or (H, W, C)
            return self._postprocess_mask(mask)
        else:
            return np.zeros((self.patch_size, self.patch_size), dtype=np.uint8)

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

    def _assemble_mask(self, masks, positions, orig_shape, padded_shape):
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
            mask = self._process_patch(patch)
            masks.append(mask)
            progress.progress(value=i/len(patches), text=f'Сегментировано: {int(100*i/len(patches))}%')
        progress.progress(value=100, text=f'Сегментировано: 100%')
        return masks


if __name__ == '__main__':
    seg_former = torch.jit.load(
        '../weights/SegFormer-B5-more-aug.pth',
        map_location='cpu'
    )
    pipe = WSISegmentationPipeline(
        model=seg_former,
        patch_size=1024
    )
    image_path = os.path.abspath(r"D:\hepatocyte_test_data\ВКР Демо\test.png")
    mask_path = os.path.abspath(r"D:\hepatocyte_test_data\ВКР Демо\predict.png")
    predict_label_viz_path = os.path.abspath(r"D:\hepatocyte_test_data\ВКР Демо\predict-label-viz-2.png")
    mask = pipe.segment(
        image_path=image_path,
        mask_save_path=mask_path)
    image = plt.imread(image_path)
    # mask = np.array(Image.open(mask_path))
    plot_segmented_mask(
        image, mask,
        filename=predict_label_viz_path,
        dpi=1200,
        show=False
    )
    # root = os.path.abspath('D:\\Hepatocyte')
    # folders = os.listdir(root)
    # folders = [
    #     '8681_20_140420201105_12', '8681_20_140420201105_2', '8681_20_140420201105_4',
    #     '9213_20_140420201107_0', '9213_20_140420201107_2', '9213_20_140420201107_4', '9213_20_140420201107_6'
    # ]
    # for folder in folders:
    #     image_path = os.path.join(root, folder, 'full_sample', 'img.png')
    #     mask_path = os.path.join(root, folder, 'full_sample', 'predict.png')
    #     predict_label_viz_path = os.path.join(root, folder, 'full_sample', 'predict_label_viz.png')
    #     print(f"Segmenting {image_path}")
    #     mask = pipe.segment(image_path, mask_path)
    #     image = plt.imread(image_path)
    #     plot_segmented_mask(
    #         image, mask,
    #         filename=predict_label_viz_path,
    #         figsize=(12, 12),
    #         dpi=1200,
    #         show=False
    #     )
