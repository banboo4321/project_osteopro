"""Pure NumPy/PyTorch input transforms shared by file and web inference."""
import numpy as np
import torch
from torch.nn import functional as F


def validate_array(image):
    if not isinstance(image, np.ndarray) or image.ndim != 3 or min(image.shape) < 8:
        raise ValueError('Expected a nonempty 3D array with each dimension >= 8.')
    if image.dtype.kind not in 'fiu' or not np.isfinite(image).all():
        raise ValueError('Expected finite real-valued input.')
    image = image.astype(np.float32)
    if not np.isfinite(image).all() or float(image.std()) < 1e-6:
        raise ValueError('Array is constant or outside the float32 range.')
    return image


def transform_array(image, spec):
    """Keep interpolation and intensity arithmetic identical to training input."""
    image = validate_array(image)
    tensor = torch.from_numpy(np.ascontiguousarray(image))[None, None]
    if tuple(image.shape) != tuple(spec['shape_dhw']):
        tensor = F.interpolate(tensor, size=spec['shape_dhw'], mode='trilinear', align_corners=False)
    if spec['normalization'] == 'per_patch_zscore':
        tensor = (tensor - tensor.mean()) / tensor.std(unbiased=False).clamp_min(1e-6)
    elif spec['normalization'] == 'hu_window':
        low, high = spec['hu_window']
        if high <= low:
            raise ValueError('Invalid HU window.')
        tensor = (tensor.clamp(low, high) - low) / (high - low) * 2 - 1
    else:
        raise ValueError('Unknown normalization.')
    if not torch.isfinite(tensor).all():
        raise ValueError('Non-finite transformed input.')
    return tensor[0]
