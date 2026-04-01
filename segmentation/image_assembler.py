"""
Image Assembler Module

This module provides functionality to assemble image patches into large-scale tiled images.
It is designed to handle very large images by organizing them into fixed-size canvas tiles,
where individual patches are positioned based on coordinates embedded in their filenames.

The ImageAssembler class reads image patches from a specified folder, extracts their
global coordinates from filenames matching the pattern "viz_{x}_{y}.{ext}", and assembles
them onto appropriately sized canvas tiles. This approach is particularly useful for
processing large images that would be impractical to handle as a single file.

Key Features:
    - Automatic canvas tile creation and management
    - Coordinate extraction from filenames using regex pattern matching
    - Support for multiple image formats (JPEG, PNG, GIF, BMP, TIFF)
    - Automatic image format conversion to RGB for consistency
    - Canvas tile persistence and efficient memory management
    - Customizable tile size and background color
    - Output saving with black border cropping

Usage Example:
    assembler = ImageAssembler(
        patch_folder="/path/to/patches",
        total_image_width=4096,
        total_image_height=4096,
        tile_size=512
    )
    canvases = assembler.assemble_images()
    assembler.save_canvases("/path/to/output", base_filename="result")
"""
import os
import re

from PIL import Image


class ImageAssembler:
    """
    A class to assemble image output from a folder into multiple fixed-size
    canvas tiles, suitable for very large images.

    Patches are expected to have their top-left coordinates embedded in their filenames
    following the pattern: "viz_{x}_{y}.jpg".
    """

    def __init__(self, patch_folder: str, total_image_width: int, total_image_height: int,
                 tile_size: int, background_color: tuple[int, int, int] = (0, 0, 0)):
        """
        Initializes the ImageAssembler with the folder containing output,
        the total logical dimensions of the large image, and the size of each tile.

        Args:
            patch_folder (str): The path to the directory containing image output.
            total_image_width (int): The total logical width of the entire image.
            total_image_height (int): The total logical height of the entire image.
            tile_size (int): The side length (in pixels) for each square canvas tile.
            background_color (tuple[int, int, int]): The RGB color to fill new canvas tiles with.
        """
        if not os.path.isdir(patch_folder):
            raise FileNotFoundError(f"Error: Patch folder not found at '{patch_folder}'")

        if not isinstance(total_image_width, int) or total_image_width <= 0:
            raise ValueError("Error: Total image width must be a positive integer.")
        if not isinstance(total_image_height, int) or total_image_height <= 0:
            raise ValueError("Error: Total image height must be a positive integer.")
        if not isinstance(tile_size, int) or tile_size <= 0:
            raise ValueError("Error: Tile size must be a positive integer.")

        self.patch_folder = patch_folder
        self.total_image_width = total_image_width
        self.total_image_height = total_image_height
        self.tile_size = tile_size
        self.background_color = background_color

        # Dictionary to store canvas tiles: {(tile_x_index, tile_y_index): PIL.Image.Image}
        self.canvases: dict[tuple[int, int], Image.Image] = {}

        # Regex to match filenames like "viz_123_456.jpg" and capture x, y, and extension
        self.filename_pattern = re.compile(r".*_(\d+)_(\d+)\.(jpg|jpeg|png|gif|bmp|tiff)$", re.IGNORECASE)

    def _get_or_create_canvas(self, tile_idx_x: int, tile_idx_y: int) -> Image.Image:
        """
        Retrieves a canvas tile from the dictionary, creating it if it doesn't exist.
        """
        tile_key = (tile_idx_x, tile_idx_y)
        if tile_key not in self.canvases:
            print(f"  Creating new canvas tile: ({tile_idx_x}, {tile_idx_y}) of size {self.tile_size}x{self.tile_size}")
            # Create a new blank canvas for this tile
            self.canvases[tile_key] = Image.new('RGB', (self.tile_size, self.tile_size), color=self.background_color)
        return self.canvases[tile_key]

    def assemble_images(self) -> dict[tuple[int, int], Image.Image]:
        """
        Iterates through the specified patch folder, loads image output,
        and pastes them onto the appropriate canvas tiles according to the
        coordinates extracted from their filenames.

        Returns:
            dict[tuple[int, int], PIL.Image.Image]: A dictionary where keys are
            (tile_x_index, tile_y_index) and values are the assembled PIL Image objects.
        """
        print(
            f"Starting image assembly into tiles (size {self.tile_size}x{self.tile_size}) for total image area {self.total_image_width}x{self.total_image_height} from '{self.patch_folder}'...")
        processed_patches_count = 0

        for filename in os.listdir(self.patch_folder):
            match = self.filename_pattern.match(filename)
            if match:
                try:
                    # Extract global x and y coordinates from the filename
                    global_x = int(match.group(1))
                    global_y = int(match.group(2))
                    patch_path = os.path.join(self.patch_folder, filename)

                    with Image.open(patch_path) as patch_image:
                        # Ensure the patch is in 'RGB' mode to match the canvas tiles
                        if patch_image.mode != 'RGB':
                            patch_image = patch_image.convert('RGB')
                        patch_image = patch_image.resize((512, 512))

                        # Determine which canvas tile this patch belongs to
                        tile_idx_x = global_x // self.tile_size
                        tile_idx_y = global_y // self.tile_size

                        # Calculate the patch's position relative to the top-left of its tile
                        relative_x = global_x % self.tile_size
                        relative_y = global_y % self.tile_size

                        # Get or create the target canvas tile
                        target_canvas = self._get_or_create_canvas(tile_idx_x, tile_idx_y)

                        # Paste the patch onto its specific tile
                        # PIL's paste method automatically clips if the pasted image exceeds the target's bounds.
                        target_canvas.paste(patch_image, (relative_x, relative_y))
                        processed_patches_count += 1
                        print(
                            f"  - Pasted '{filename}' (global {global_x},{global_y}) onto tile ({tile_idx_x},{tile_idx_y}) at relative ({relative_x},{relative_y})")

                except ValueError as e:
                    print(f"  Skipping '{filename}': Could not parse coordinates or invalid image data. Error: {e}")
                except Exception as e:
                    print(f"  Skipping '{filename}': An unexpected error occurred during processing. Error: {e}")
            else:
                print(f"  Skipping '{filename}': Does not match the expected filename pattern 'viz_x_y.ext'.")

        if processed_patches_count == 0:
            print("No matching image output were found or processed in the specified folder.")
        else:
            print(f"Successfully processed {processed_patches_count} output.")

        return self.canvases

    def save_canvases(self, output_directory: str, base_filename: str = "assembled_tile", format: str = "JPEG"):
        """
        Saves all assembled canvas tiles to the specified directory.

        Args:
            output_directory (str): The path to the directory where tiles will be saved.
            base_filename (str): The base name for the output tile files.
                                 Files will be named like 'base_filename_X_Y.format'.
            format (str): The image format to save tiles in (e.g., "JPEG", "PNG").
        """
        if not self.canvases:
            print("No canvases to save. Run assemble_images() first.")
            return

        os.makedirs(output_directory, exist_ok=True)
        print(f"\nSaving {len(self.canvases)} assembled canvas tiles to '{output_directory}'...")

        for (tile_idx_x, tile_idx_y), canvas in self.canvases.items():
            cropped_canvas = self.crop_black_border(canvas)
            output_filepath = os.path.join(output_directory,
                                           f"{base_filename}_{tile_idx_x}_{tile_idx_y}.{format.lower()}")
            try:
                cropped_canvas.save(output_filepath, format=format)
                print(f"  Saved '{os.path.basename(output_filepath)}'")
            except Exception as e:
                print(f"  Error saving tile ({tile_idx_x},{tile_idx_y}) to '{output_filepath}': {e}")
        print("Saving complete.")

    def crop_black_border(self, img):
        bbox = img.getbbox()
        cropped_img = img.crop(bbox)
        return cropped_img
