"""Data loading and preprocessing utilities for continual learning."""

from .datasets import (
    ContinualLearningDataset,
    VLMDataset,
    get_dataset_info,
    DATASET_CONFIGS,
)
from .loaders import (
    create_continual_loaders,
    create_task_loaders,
    get_transforms,
    get_clip_transforms,
)
from .reference_datasets import (
    create_reference_dataloaders,
    create_infinite_reference_dataloaders,
    get_reference_dataset_stats,
)

__all__ = [
    "ContinualLearningDataset",
    "VLMDataset",
    "get_dataset_info",
    "DATASET_CONFIGS",
    "create_continual_loaders",
    "create_task_loaders",
    "get_transforms",
    "get_clip_transforms",
    "create_reference_dataloaders",
    "create_infinite_reference_dataloaders",
    "get_reference_dataset_stats",
]
