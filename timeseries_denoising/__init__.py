"""
timeseries_denoising — encoder-decoder denoising for multi-channel timeseries.
v2: z-score normalization + 22-input / 6-output support
"""

from .dataset import (
    TimeseriesDenoisingDataset,
    create_dataloaders,
    compute_normalization_stats,
    DEFAULT_FEATURES,
    TARGET_FEATURES,
)
from .model import (
    TimeseriesDenoisingModel,
    CompactDenoisingModel,
    create_denoising_model,
)

__all__ = [
    "TimeseriesDenoisingDataset",
    "create_dataloaders",
    "compute_normalization_stats",
    "DEFAULT_FEATURES",
    "TARGET_FEATURES",
    "TimeseriesDenoisingModel",
    "CompactDenoisingModel",
    "create_denoising_model",
]
