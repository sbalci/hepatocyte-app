import time

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_select import image_select
from streamlit_image_zoom import image_zoom
from PIL import Image

import os

from segmentation.pipeline import WSISegmentationStreamlitPipeline
from utils import buffer_to_pil, pil_to_np, blend_image_mask, compute_morphometry, generate_color_circle, load_model, \
    colorify_mask

st.html(
    """
    <style>
        .stMainBlockContainer {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 2rem;
        }
    </style>
    """
)

if 'current_patient' not in st.session_state:
    st.warning('Пациент не выбран')
else:
    st.markdown(f"# Страница пациента: {st.session_state['current_patient']}")

    patient_data_path = os.path.join('data', st.session_state['current_patient'])
    new_analysis, history = st.tabs(['Новый анализ', 'История анализов'])

    with new_analysis:
        buffer = st.file_uploader(
            label='Загрузить изображение для анализа',
            type='png',
        )
        if buffer:
            wsi = buffer_to_pil(buffer)
            model = load_model('C:\\Users\\melik\\PycharmProjects\\hepatocyte-app\\weights\\segformer-mit_b4-tversky-st-nn-norm-6epoch-scripted.pth')
            result = \
                WSISegmentationStreamlitPipeline(model, patch_size=1024)\
                    .segment(image=pil_to_np(wsi), return_as_pil=True)
            current_run_path = os.path.join(patient_data_path, buffer.file_id)
            os.mkdir(current_run_path)
            wsi_icon = wsi.resize((256, 256))
            wsi_icon.save(os.path.join(current_run_path, "icon.png"))
            wsi.save(os.path.join(current_run_path, "source-image.png"))
            result.save(os.path.join(current_run_path, "predicted-mask.png"))
            class_colors = {
                0: (0.0, 0.0, 0.0),  # черный – фон
                1: (0.90, 0.10, 0.14),  # ярко-красный
                2: (0.12, 0.25, 0.89),  # чисто-синий
                3: (0.55, 0.02, 0.82),  # насыщенно-фиолетовый
            }
            colored_mask = colorify_mask(pil_to_np(result), class_colors)
            colored_pil_mask = Image.fromarray((colored_mask * 255).astype(np.uint8))
            colored_pil_mask.save(os.path.join(current_run_path, "predicted-mask-colored.png"))
            st.success('Изображение успешно сегментировано')
            time.sleep(5)
            st.session_state.clear()
            st.rerun()

    with history:
        previous_runs = os.listdir(patient_data_path) if os.path.exists(patient_data_path) else None
        previous_runs.sort(key=lambda x: os.path.getmtime(os.path.join(patient_data_path, x)), reverse=True)
        if previous_runs:
            icon_paths = [os.path.join(patient_data_path, pr, 'icon.png') for pr in previous_runs]
            col1, col2, col3 = st.columns([0.18, 0.41, 0.41])
            with col1:
                with st.container(height=560):
                    selected_img_idx = image_select(
                        'Анализы',
                        icon_paths,
                        use_container_width=False,
                        return_value='index'
                    )

            with col2:
                show_mask = st.toggle('Маска сегментации', value=True)
                selected_image_path = os.path.join(
                    patient_data_path, previous_runs[selected_img_idx], 'source-image.png'
                )
                predicted_mask_path = os.path.join(
                    patient_data_path, previous_runs[selected_img_idx], 'predicted-mask.png'
                )
                colored_mask_path = os.path.join(
                    patient_data_path, previous_runs[selected_img_idx], 'predicted-mask-colored.png'
                )
                image = Image.open(selected_image_path)
                predicted_mask = Image.open(predicted_mask_path)
                color_mask = Image.open(colored_mask_path)
                if show_mask:
                    blended = blend_image_mask(image, color_mask)
                    image_zoom(
                        blended,
                        size=512,
                        mode='dragmove',
                        keep_aspect_ratio=True,
                        keep_resolution=True,
                        zoom_factor=10
                    )
                else:
                    image_zoom(
                        image,
                        mode='dragmove',
                        keep_resolution=True,
                        zoom_factor=10
                    )

            with col3:
                st.markdown('###')
                st.markdown('## Морфометрия')
                morphometry_results = compute_morphometry(pil_to_np(predicted_mask))
                st.dataframe(
                    pd.DataFrame({
                        'Тип': morphometry_results.keys(),
                        'Количество': morphometry_results.values()
                    }),
                    hide_index=True,
                    use_container_width=False)
