import os.path

import albumentations as A
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_image_zoom import image_zoom

from segmentation.data_processor import StandardImageProcessor
from segmentation.image_assembler import ImageAssembler
from segmentation.morphometry import MorphometryCalculator
from segmentation.pipeline import WSISegmentationStreamlitPipeline
from segmentation.visualizer import PredictVisualizer
from utils import buffer_to_pil, load_model

st.header('HepatocyteAI | Demo')

buffer = st.file_uploader(
    label='Загрузить изображение для анализа',
    type='png',
)
model = load_model('weights/segformer-mit_b5-jit.pth')

if buffer:
    pil_image = buffer_to_pil(buffer)
    demo_image_path = 'data/demo/demo-image.jpg'
    pil_image.save(demo_image_path)
    c1, c2, c3 = st.columns([0.1, 0.8, 0.1])
    with c2:
        src_img_placeholder = st.empty()
        src_img_placeholder.image(pil_image)
    _, c2, _ = st.columns(3)
    with c2:
        segment_button_placeholder = st.empty()
        segment_button = segment_button_placeholder.button('Segment')

    if segment_button:
        src_img_placeholder.empty()
        segment_button_placeholder.empty()
        # Init image processor
        to_gray_transforms = A.Compose([A.ToGray(p=1.0, method="weighted_average")])
        wsi_processor = StandardImageProcessor(
            file_path=demo_image_path,
            patch_size=512,
            transforms=to_gray_transforms
        )

        # Init visualizer
        class_names = [
            'background',
            'Non nuclear cells',
            'Normal cells',
            'Steatosis',
        ]
        class_colors = {
            0: (1.0, 1.0, 1.0),  # фон
            1: (0.8, 0.2, 0.2),  # красный
            2: (0.3, 0.7, 0.3),  # зелёный
            3: (1.0, 0.9, 0.3),  # желтый
        }
        visualizer = PredictVisualizer(class_colors=class_colors, class_names=class_names)

        # Init pipe
        pipe = WSISegmentationStreamlitPipeline(
            model=model,
            data_processor=wsi_processor,
            predict_visualizer=visualizer,
            batch_size=1
        )
        root = os.path.abspath(r'C:\Users\melik\PycharmProjects\hepatocyte-app\data\demo\output')
        pipe.patched_segment(root)
        info_placeholder = st.empty()
        info_placeholder.info('Assembling...')
        assembler = ImageAssembler(os.path.join(root, 'visual', 'patches'), 10_000, 10_000, 2_500)
        assembled_tiles = assembler.assemble_images()
        assembler.save_canvases(os.path.join(root, 'assembled'))
        info_placeholder.empty()
        index_name_mapping = {1: 'Non nuclear cells', 2: 'Normal cells', 3: 'Steatosis'}
        mc = MorphometryCalculator(index_name_mapping)
        mc.compute_morphometry(
            image_dir=os.path.join(root, 'visual', 'patches'),
            mask_dir=os.path.join(root, 'predict', 'patches'),
            report_path=os.path.join(root, 'morphometry.xlsx')
        )
        image_column, stat_column = st.columns([4, 1])
        with image_column:
            image = Image.open(os.path.join(root, 'assembled', 'assembled_tile_0_0.jpeg'))
            image_zoom(image, mode='dragmove', keep_resolution=True)
        with stat_column:
            df = pd.read_excel(os.path.join(root, 'morphometry.xlsx'), index_col=0)
            df = df.round(2)
            df['Area, %'] *= 100
            st.dataframe(df, hide_index=True)
