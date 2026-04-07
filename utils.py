from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def load_model(path: str, device='cpu'):
    model = torch.jit.load(
        path,
        map_location=device
    )
    return model
