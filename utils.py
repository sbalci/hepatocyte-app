"""Utility components for web application."""
from functools import lru_cache

import numpy as np
import torch
from scipy import ndimage
from PIL import Image
import matplotlib.pyplot as plt

from typing import Dict, Tuple
from enum import Enum


@lru_cache(maxsize=1)
def load_model(path: str, device='cpu'):
    model = torch.jit.load(
        path,
        map_location=device
    )
    return model
