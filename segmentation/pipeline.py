import argparse
import os
from typing import Optional, Union, List

import albumentations as A
import numpy as np
import streamlit as st
import torch
from PIL import Image
from tqdm import tqdm

from segmentation.data_processor import AbstractImageProcessor, WholeSlideImageProcessor, StandardImageProcessor
from segmentation.visualizer import PredictVisualizer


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
            batch_size: int = 4, device: str = 'cpu'):
        self.model = model
        self.data_processor = data_processor
        self.predict_visualizer = predict_visualizer
        self.batch_size = batch_size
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

    def patched_segment(self, patches_save_dir: str = None):
        """

        Args:
            image_path:
            image:
            patches_save_dir:

        Returns:

        """
        patches_save_dir = os.path.abspath(patches_save_dir)
        if not os.path.exists(patches_save_dir):
            os.mkdir(patches_save_dir)
            os.mkdir(os.path.join(patches_save_dir, 'predict'))
            os.mkdir(os.path.join(patches_save_dir, 'predict', 'output'))
            os.mkdir(os.path.join(patches_save_dir, 'visual'))
            os.mkdir(os.path.join(patches_save_dir, 'visual', 'output'))

        predict_patches_save_dir = os.path.join(patches_save_dir, 'predict', 'output')
        visual_patches_save_dir = os.path.join(patches_save_dir, 'visual', 'output')
        batch = []
        coords = []
        for patch, (x, y) in tqdm(self.data_processor.get_patches()):
            if patch.std() < 10:
                continue
            batch.append(patch)
            coords.append((x, y))
            if len(batch) == self.batch_size:
                masks = self._predict_batch(batch)
                for image, mask, (x_, y_) in zip(batch, masks, coords):
                    self._save_mask(mask, os.path.join(predict_patches_save_dir, f'predict_{x_}_{y_}.jpg'))
                    self.predict_visualizer.visualize_segmentation(
                        image, mask,
                        filename=os.path.join(visual_patches_save_dir, f'vis_{x_}_{y_}.jpg'),
                        add_legend=False
                    )
                batch = []
                coords = []

    def _predict_batch(self, patch_batch: List[np.ndarray]) -> List[np.ndarray]:
        """
        Выполняет инференс модели на батче патчей.

        Args:
            patch_batch (List[np.ndarray]): Список патчей в виде numpy-массивов.

        Returns:
            List[np.ndarray]: Список предсказанных сегментационных масок.
        """
        patch_tensors = [self._preprocess_patch(p) for p in patch_batch]
        batch_tensor = torch.stack(patch_tensors).to(self.device).squeeze()
        if len(batch_tensor.shape) == 3:
            batch_tensor = batch_tensor.unsqueeze(0)
        print("Batch tensor shape: ", batch_tensor.shape)
        with torch.no_grad():
            masks_batch = self.model(batch_tensor)
        masks_batch_np = masks_batch.cpu().numpy()
        processed_masks = [self._postprocess_mask(mask) for mask in masks_batch_np]
        return processed_masks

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

    def _save_mask(self, mask, path):
        mask_uint8 = mask.astype(np.uint8)
        img = Image.fromarray(mask_uint8, mode='L')
        img.save(path)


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
        patches_save_dir = os.path.abspath(patches_save_dir)
        if not os.path.exists(patches_save_dir):
            os.mkdir(patches_save_dir)
            os.mkdir(os.path.join(patches_save_dir, 'predict'))
            os.mkdir(os.path.join(patches_save_dir, 'predict', 'patches'))
            os.mkdir(os.path.join(patches_save_dir, 'visual'))
            os.mkdir(os.path.join(patches_save_dir, 'visual', 'patches'))

        predict_patches_save_dir = os.path.join(patches_save_dir, 'predict', 'patches')
        visual_patches_save_dir = os.path.join(patches_save_dir, 'visual', 'patches')
        batch = []
        coords = []
        i = 0
        total = self.data_processor.width // self.data_processor.patch_size \
            * self.data_processor.height // self.data_processor.patch_size
        print('Total patches number', total)
        progress_bar_placeholder = st.empty()
        progress_bar = progress_bar_placeholder.progress(value=0.0, text=f'Segmentation...')
        for patch, (x, y) in self.data_processor.get_patches():
            if patch.std() < 10:
                i = (i + 1) / total
                progress_bar.progress(value=i, text=f'Segmentation...')
                continue
            batch.append(patch)
            coords.append((x, y))
            if len(batch) == self.batch_size:
                masks = self._predict_batch(batch)
                i = (i + self.batch_size) / total
                progress_bar.progress(value=i, text=f'Segmentation...')
                for image, mask, (x_, y_) in zip(batch, masks, coords):
                    self._save_mask(mask, os.path.join(predict_patches_save_dir, f'predict_{x_}_{y_}.jpg'))
                    self.predict_visualizer.visualize_segmentation(
                        image, mask,
                        filename=os.path.join(visual_patches_save_dir, f'vis_{x_}_{y_}.jpg'),
                        add_legend=False
                    )
                batch = []
                coords = []
            print("i-th from patches", i)
        progress_bar_placeholder.empty()


def main():
    parser = argparse.ArgumentParser(description='WSI Segmentation Pipeline')
    parser.add_argument('--wsi-path', type=str)
    parser.add_argument('--save-path', type=str)
    parser.add_argument('--batch-size', type=int, default=1)
    args = parser.parse_args()
    # Init model
    model_path = r"C:\Users\melik\PycharmProjects\hepatocyte-train\weights\segformer-mit_b5-jit.pth"
    seg_former = torch.jit.load(model_path, map_location='cpu')
    seg_former.eval()

    # Init data processor
    to_gray_transforms = A.Compose([A.ToGray(p=1.0, method="weighted_average")])
    if args.wsi_path.endswith('tif'):
        wsi_processor = WholeSlideImageProcessor(
            file_path=args.wsi_path,
            patch_size=512,
            transforms=to_gray_transforms)
    else:
        raise NotImplementedError
        # wsi_processor = StandardImageProcessor(
        #     file_path=args.wsi_path,
        #     patch_size=512,
        #     transforms=to_gray_transforms)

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
        predict_visualizer=visualizer,
        batch_size=args.batch_size
    )
    pipe.patched_segment(
        patches_save_dir=args.save_path
    )


if __name__ == '__main__':
    # main()
    # Init model
    model_path = r"C:\Users\melik\PycharmProjects\hepatocyte-train\weights\segformer-mit_b5-jit.pth"
    seg_former = torch.jit.load(model_path, map_location='cpu')
    seg_former.eval()

    # Init data processor
    to_gray_transforms = A.Compose([A.ToGray(p=1.0, method="weighted_average")])
    files = [
        '29129-23.tif',
        '5278-23.tif',
        '37426-23.tif',
        '33450-23.tif',
        '6971-23.tif',
        '9702-23.tif'
    ]
    wsi_paths = [os.path.join(os.path.abspath("E:\\Данные"), f) for f in files]
    save_paths = [os.path.join(os.path.abspath("E:\\Predict"), f[:-4]) for f in files]
    for wsi_path, save_path in zip(wsi_paths, save_paths):
        print(f"Processing {wsi_path}")
        wsi_processor = WholeSlideImageProcessor(
            file_path=wsi_path,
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
            predict_visualizer=visualizer,
            batch_size=4
        )
        pipe.patched_segment(
            patches_save_dir=save_path
        )
