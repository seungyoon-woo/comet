"""Data loaders and transforms for continual learning."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple
import logging
import json
import random

from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import transforms
import numpy as np

from src.data.datasets import VLMDataset, ContinualLearningDataset

logger = logging.getLogger(__name__)


def _balanced_few_shot_indices(
    samples: List[Tuple[Any, int]],
    shots_per_class: int,
    seed: int = 42,
) -> List[int]:
    if shots_per_class == -1:
        return list(range(len(samples)))
    if shots_per_class <= 0:
        raise ValueError(
            f"shots_per_class must be -1 (full-shot) or > 0, got {shots_per_class}"
        )

    by_class: Dict[int, List[int]] = defaultdict(list)
    for idx, (_, label) in enumerate(samples):
        by_class[int(label)].append(idx)

    rng = np.random.default_rng(seed=seed)
    selected_indices: List[int] = []
    for _, idxs in by_class.items():
        if shots_per_class >= len(idxs):
            selected_indices.extend(idxs)
        else:
            selected_indices.extend(
                rng.choice(idxs, size=shots_per_class, replace=False).tolist()
            )

    rng.shuffle(selected_indices)
    return selected_indices


def get_transforms(
    image_size: int = 224,
    augment: bool = True,
    normalize: bool = True,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> Dict[str, transforms.Compose]:
    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]

    base_transforms = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ]

    train_transforms = [
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
    ]

    if augment:
        train_transforms.extend([
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1
            ),
            transforms.RandomRotation(degrees=10),
            transforms.RandomPerspective(distortion_scale=0.1, p=0.3),
        ])

    train_transforms.extend([
        transforms.ToTensor(),
    ])

    if normalize:
        normalize_transform = transforms.Normalize(mean=mean, std=std)
        train_transforms.append(normalize_transform)
        base_transforms.append(normalize_transform)

    val_transforms = base_transforms.copy()

    return {
        "train": transforms.Compose(train_transforms),
        "val": transforms.Compose(val_transforms),
        "test": transforms.Compose(val_transforms),
    }


def get_clip_transforms(image_size: int = 224) -> Dict[str, transforms.Compose]:
    clip_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711]
        ),
    ])

    train_transforms = transforms.Compose([
        transforms.Resize((image_size + 8, image_size + 8)),
        transforms.RandomCrop((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711]
        ),
    ])

    return {
        "train": train_transforms,
        "val": clip_transforms,
        "test": clip_transforms,
    }


def create_task_loaders(
    dataset: VLMDataset,
    batch_size: int = 64,
    val_split: float = 0.2,
    num_workers: int = 8,
    pin_memory: bool = True,
    transforms_dict: Optional[Dict[str, transforms.Compose]] = None,
) -> Tuple[DataLoader, DataLoader]:
    if transforms_dict is None:
        transforms_dict = get_clip_transforms()

    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    np.random.seed(42)
    np.random.shuffle(indices)

    split_idx = int(val_split * dataset_size)
    train_indices = indices[split_idx:]
    val_indices = indices[:split_idx]

    if hasattr(dataset, "transform") and dataset.transform is not None:
        raise ValueError(
            "create_task_loaders expects `dataset.transform` to be None so that "
            "it can safely apply task-specific transforms without double-applying them."
        )

    class _VLMDatasetView(Dataset):
        def __init__(
            self,
            base_dataset: VLMDataset,
            indices: List[int],
            transform: Optional[transforms.Compose],
        ) -> None:
            self.base_dataset = base_dataset
            self.indices = indices
            self.transform = transform

        def __len__(self) -> int:
            return len(self.indices)

        def __getitem__(self, idx: int):
            base_idx = self.indices[idx]
            image, label = self.base_dataset[base_idx]
            if self.transform is not None:
                image = self.transform(image)
            return image, label

    train_dataset = _VLMDatasetView(
        base_dataset=dataset,
        indices=train_indices,
        transform=transforms_dict["train"],
    )
    val_dataset = _VLMDatasetView(
        base_dataset=dataset,
        indices=val_indices,
        transform=transforms_dict["val"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=len(train_dataset) >= batch_size,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    logger.info(
        f"Created task loaders: train={len(train_dataset)}, val={len(val_dataset)}, "
        f"batch_size={batch_size}"
    )

    return train_loader, val_loader


def create_continual_loaders(
    continual_dataset: ContinualLearningDataset,
    task_id: int,
    batch_size: int = 64,
    val_split: float = 0.2,
    num_workers: int = 8,
    pin_memory: bool = True,
    transform_type: str = "clip",
    image_size: int = 224,
    use_official_test_split: bool = True,
    few_shot: int = -1,
    few_shot_seed: int = 42,
) -> Tuple[DataLoader, DataLoader, List[str]]:

    if transform_type == "clip":
        try:
            ds_name = continual_dataset.dataset_sequence[int(task_id)]
        except Exception:
            ds_name = None
        transforms_dict = get_clip_transforms(image_size)
    else:
        transforms_dict = get_transforms(image_size)

    train_dataset, class_names = continual_dataset.get_task_dataset(task_id, split="train")

    effective_shots = int(few_shot)
    sampling_cfg = getattr(train_dataset, "sampling_config", {}) or {}
    if sampling_cfg.get("shots_per_class") is not None:
        effective_shots = int(sampling_cfg["shots_per_class"])

    if effective_shots != -1:
        if not hasattr(train_dataset, "samples"):
            raise TypeError(
                "few-shot selection expects a VLMDataset-like object with a `.samples` attribute"
            )
        selected_indices = _balanced_few_shot_indices(
            samples=getattr(train_dataset, "samples"),
            shots_per_class=effective_shots,
            seed=int(few_shot_seed),
        )
        samples = getattr(train_dataset, "samples")
        train_dataset.samples = [samples[i] for i in selected_indices]
        del samples, selected_indices
        logger.info(
            "Task %d few-shot enabled: shots_per_class=%d -> train_samples=%d",
            task_id,
            effective_shots,
            len(train_dataset),
        )

    if use_official_test_split:
        test_dataset, test_class_names = continual_dataset.get_task_dataset(
            task_id, split="test"
        )

        if class_names != test_class_names:
            logger.warning(
                f"Task {task_id}: train and test class names differ. "
                f"Train: {len(class_names)} classes, Test: {len(test_class_names)} classes"
            )

        class _TransformWrapper(Dataset):
            def __init__(self, base_dataset: Dataset, transform):
                self.base_dataset = base_dataset
                self.transform = transform

            def __len__(self):
                return len(self.base_dataset)

            def __getitem__(self, idx):
                image, label = self.base_dataset[idx]
                if self.transform is not None:
                    image = self.transform(image)
                return image, label

        train_wrapped = _TransformWrapper(train_dataset, transforms_dict["train"])
        test_wrapped = _TransformWrapper(test_dataset, transforms_dict["test"])

        train_loader = DataLoader(
            train_wrapped,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=len(train_wrapped) >= batch_size,
        )

        val_loader = DataLoader(
            test_wrapped,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )

        logger.info(
            f"Created continual learning loaders for task {task_id} ({len(class_names)} classes): "
            f"train={len(train_dataset)} (official train+val), test={len(test_dataset)} (official test)"
        )
    else:
        train_loader, val_loader = create_task_loaders(
            dataset=train_dataset,
            batch_size=batch_size,
            val_split=val_split,
            num_workers=num_workers,
            pin_memory=pin_memory,
            transforms_dict=transforms_dict,
        )

        logger.info(
            f"Created continual learning loaders for task {task_id} ({len(class_names)} classes) "
            f"using random {1-val_split:.0%}/{val_split:.0%} train/val split"
        )

    return train_loader, val_loader, class_names


def create_test_loader(
    dataset: VLMDataset,
    batch_size: int = 128,
    num_workers: int = 8,
    pin_memory: bool = True,
    transform: Optional[transforms.Compose] = None,
) -> DataLoader:
    if transform is not None:
        dataset.transform = transform

    test_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return test_loader
