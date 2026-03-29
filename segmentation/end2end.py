import os
from typing import Dict, List, Tuple, Any

import albumentations as A
from tqdm import tqdm

from segmentation.image_iterators import StandardImageIterator
from segmentation.image_assembler import ImageAssembler
from segmentation.morphometry import MorphometryCalculator
from segmentation.pipeline import WSISegmentationPipeline
from segmentation.visualizer import PredictVisualizer
from utils import load_model


class End2EndPipeline:
    """
    Класс для выполнения полного цикла обработки WSI изображений:
    1. Патчевая сегментация с помощью заданной модели.
    2. Сборка полноразмерных визуализаций и масок из патчей.
    3. Расчет морфометрических показателей и сохранение отчета.
    """

    def __init__(
            self,
            model: Any,
            image_path: str,
            output_root: str,
            patch_size: int = 512,
            batch_size: int = 1,
            transforms: A.Compose = None,
            class_names: List[str] = None,
            class_colors: Dict[int, Tuple[float, float, float]] = None,
            canvas_width: int = 10000,
            canvas_height: int = 10000,
            tile_size: int = 2500,
    ):
        """
        Инициализирует полный конвейер обработки.

        Args:
            model (Any): Обученная модель для сегментации.
            image_path (str): Путь к исходному WSI изображению.
            output_root (str): Корневая директория для сохранения всех результатов.
            patch_size (int): Размер патча для нарезки изображения.
            batch_size (int): Размер пакета (batch size) для модели.
            transforms (A.Compose, optional): Преобразования изображений от Albumentations.
                                              Если None, используется преобразование в оттенки серого.
            class_names (List[str], optional): Список имен классов. Если None, используются значения по умолчанию.
            class_colors (Dict, optional): Словарь цветов для классов. Если None, используются значения по умолчанию.
            canvas_width (int): Ширина холста для сборки изображения.
            canvas_height (int): Высота холста для сборки изображения.
            tile_size (int): Размер плитки для сборки.
        """
        self.model = model
        self.image_path = image_path
        self.output_root = os.path.abspath(output_root)
        self.canvas_height = canvas_height
        self.canvas_width = canvas_width
        self.tile_size = tile_size

        # --- Конфигурация компонентов ---

        # 1. Трансформации
        if transforms is None:
            self.transforms = A.Compose([A.ToGray(p=1.0, method="weighted_average")])
        else:
            self.transforms = transforms

        # 2. Процессор данных (WSI)
        self.wsi_processor = StandardImageIterator(
            file_path=self.image_path,
            patch_size=patch_size,
            transforms=self.transforms
        )

        # 3. Визуализатор
        self.class_names = class_names
        self.class_colors = class_colors
        self.visualizer = PredictVisualizer(
            class_colors=self.class_colors,
            class_names=self.class_names
        )

        # 4. Пайплайн сегментации
        self.segmentation_pipe = WSISegmentationPipeline(
            model=self.model,
            data_processor=self.wsi_processor,
            predict_visualizer=self.visualizer,
            batch_size=batch_size
        )

        # --- Пути для сохранения результатов ---
        self.src_patches_dir = os.path.join(self.output_root, 'source_patches')
        self.visual_patches_dir = os.path.join(self.output_root, 'visual_patches')
        self.predict_patches_dir = os.path.join(self.output_root, 'predict_patches')
        self.assembled_dir = os.path.join(self.output_root, 'assembled')
        self.morphometry_report_path = os.path.join(self.output_root, 'morphometry.xlsx')

        # 5. Сборщик изображений
        self.assembler = None

        # 6. Калькулятор морфометрии
        index_name_mapping = {
            i: name for i, name in enumerate(self.class_names) if name != 'background'
        }
        self.morpho_calculator = MorphometryCalculator(index_name_mapping)

    def run(self):
        """
        Запускает полный цикл обработки изображения.
        """
        print(f"Запуск конвейера. Результаты будут сохранены в: {self.output_root}")

        # Шаг 1: Патчевая сегментация
        print("Шаг 1/3: Выполнение сегментации...")
        self.segmentation_pipe.patched_segment(self.output_root)
        print("Сегментация завершена.")

        # Шаг 2: Сборка изображений из патчей
        print("Шаг 2/3: Сборка результирующих изображений...")
        self.assembler = ImageAssembler(
            self.visual_patches_dir,
            self.canvas_width,
            self.canvas_height,
            self.tile_size
        )
        self.assembler.assemble_images()
        self.assembler.save_canvases(
            os.path.join(self.assembled_dir, 'visual'),
            base_filename="assembled_vis"
        )

        self.assembler = ImageAssembler(
            self.predict_patches_dir,
            self.canvas_width,
            self.canvas_height,
            self.tile_size
        )
        self.assembler.assemble_images()
        self.assembler.save_canvases(
            os.path.join(self.assembled_dir, 'predict'),
            base_filename="assembled_predict"
        )

        self.assembler = ImageAssembler(
            self.src_patches_dir,
            self.canvas_width,
            self.canvas_height,
            self.tile_size
        )
        self.assembler.assemble_images()
        self.assembler.save_canvases(
            os.path.join(self.assembled_dir, 'source'),
            base_filename="assembled_src"
        )
        print(f"Собранные изображения сохранены в: {self.assembled_dir}")

        # Шаг 3: Расчет морфометрии
        print("Шаг 3/3: Расчет морфометрии...")
        self.morpho_calculator.compute_morphometry(
            image_dir=self.visual_patches_dir,
            mask_dir=self.predict_patches_dir,
            report_path=self.morphometry_report_path
        )
        print(f"Отчет по морфометрии сохранен: {self.morphometry_report_path}")

        print("\nОбработка успешно завершена.")


if __name__ == '__main__':
    # Path to model file (.pth)
    model_path = 'path/to/file.pth'
    segmentation_model = load_model(model_path)

    # Set class names and colors on visual representations
    class_names = [
        'Background',
        'Balloon',
        'Mesenchymal cells',
        'Non nuclear cells',
        'Normal cells',
        'Steatosis'
    ]
    class_colors = {
        0: (1.0, 1.0, 1.0),  # transparent
        1: (0.8, 0.2, 0.2),  #
        2: (0.3, 0.7, 0.3),  #
        3: (1.0, 0.9, 0.3),  #
        4: (0.1, 0.5, 0.8),  #
        5: (0.4, 0.1, 0.6)   #
    }

    # Path to image
    input_paths = [
        "D:\\Hepatocyte\\7939_20_310320201319_19_2\\full_sample\\img.png",
    ]

    # Path to output directory
    output_paths = [
        "D:\\hepatocytes\\predictions_5cl\\7939_20_310320201319_19_2"
    ]

    # Run pipeline for each image
    for input_path, output_path in zip(input_paths, output_paths):
        pipeline = End2EndPipeline(
            model=segmentation_model,
            image_path=input_path,
            output_root=output_path,
            class_names=class_names,
            class_colors=class_colors
        )
        pipeline.run()
