"""Reference datasets for knowledge distillation."""

import os
import pandas as pd
from typing import List, Optional, Tuple, Dict, Any
from pathlib import Path
import random
import logging

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

logger = logging.getLogger(__name__)


class ReferenceImageDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        transform: Optional[transforms.Compose] = None,
        max_images: Optional[int] = None,
        max_classes: Optional[int] = None,
        imagenet_mode: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.max_images = max_images
        self.max_classes = max_classes
        self.imagenet_mode = imagenet_mode

        if not self.imagenet_mode:
            self.imagenet_mode = self._detect_imagenet_structure()

        self.image_paths, self.class_info = self._collect_image_paths()

        if max_images is not None and len(self.image_paths) > max_images:
            self.image_paths = random.sample(self.image_paths, max_images)

        if self.imagenet_mode and self.class_info:
            logger.info(f"📸 ReferenceImageDataset (ImageNet mode) initialized:")
            logger.info(f"   - {len(self.image_paths)} images from {len(self.class_info)} classes")
            logger.info(f"   - Data dir: {data_dir}")
            logger.info(f"   - Sample classes: {list(self.class_info.keys())[:5]}...")
        else:
            logger.info(f"📸 ReferenceImageDataset initialized with {len(self.image_paths)} images from {data_dir}")

    def _detect_imagenet_structure(self) -> bool:
        if not self.data_dir.exists():
            return False

        subdirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        if len(subdirs) < 10:
            return False

        imagenet_pattern_count = 0
        for subdir in subdirs[:20]:
            if subdir.name.startswith('n') and len(subdir.name) == 9 and subdir.name[1:].isdigit():
                imagenet_pattern_count += 1

        is_imagenet = imagenet_pattern_count > len(subdirs[:20]) * 0.5

        if is_imagenet:
            logger.info(f"🔍 Detected ImageNet-1k structure: {len(subdirs)} class directories")

        return is_imagenet

    def _collect_image_paths(self) -> Tuple[List[Path], Dict[str, int]]:
        image_paths = []
        class_info = {}

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        if self.imagenet_mode:
            image_paths, class_info = self._collect_imagenet_paths()
        else:
            image_paths = self._collect_general_paths()
            class_info = {}

        if not image_paths:
            raise ValueError(f"No image files found in {self.data_dir}")

        return image_paths, class_info

    def _collect_imagenet_paths(self) -> Tuple[List[Path], Dict[str, int]]:
        image_paths = []
        class_info = {}

        class_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]

        if self.max_classes is not None and len(class_dirs) > self.max_classes:
            class_dirs = random.sample(class_dirs, self.max_classes)
            logger.info(f"🎯 Limited to {self.max_classes} classes out of {len(list(self.data_dir.iterdir()))}")

        for class_dir in class_dirs:
            class_images = []
            for file in class_dir.iterdir():
                if file.is_file() and file.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}:
                    class_images.append(file)

            if class_images:
                class_info[class_dir.name] = len(class_images)
                image_paths.extend(class_images)

        logger.info(f"📊 ImageNet stats: {len(class_info)} classes, {len(image_paths)} total images")

        return image_paths, class_info

    def _collect_general_paths(self) -> List[Path]:
        image_paths = []
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                    image_paths.append(Path(root) / file)

        return image_paths

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        image_path = self.image_paths[idx]
        try:
            image = Image.open(image_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
                return image
            else:
                from .loaders import get_clip_transforms
                clip_transforms = get_clip_transforms()
                return clip_transforms['val'](image)

        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {e}")
            fallback = Image.new('RGB', (224, 224), (0, 0, 0))
            if self.transform:
                return self.transform(fallback)
            else:
                from .loaders import get_clip_transforms
                clip_transforms = get_clip_transforms()
                return clip_transforms['val'](fallback)


class ReferenceTextDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        text_column: str = 'title',
        max_texts: Optional[int] = None,
    ):
        self.csv_path = Path(csv_path)
        self.text_column = text_column

        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        try:
            df = pd.read_csv(self.csv_path, sep='\t')
        except Exception:
            df = pd.read_csv(self.csv_path)

        if text_column not in df.columns:
            candidate_columns = [
                "title",
                "caption",
                "text",
                "sentence",
                "description",
                "alt_text",
                "AltText",
            ]
            fallback_col = next((c for c in candidate_columns if c in df.columns), None)
            if fallback_col is not None:
                logger.warning(
                    f"Column '{text_column}' not found in {self.csv_path.name}; "
                    f"falling back to '{fallback_col}'. Available: {list(df.columns)}"
                )
                self.text_column = fallback_col
            else:
                try:
                    df2 = pd.read_csv(self.csv_path, sep='\t', header=None)
                except Exception:
                    df2 = pd.read_csv(self.csv_path, header=None)
                if df2.shape[1] >= 1:
                    import re
                    url_pattern = re.compile(r"(https?://|www\.|\.jpg|\.jpeg|\.png|\.gif)", re.IGNORECASE)
                    best_idx = 0
                    best_score = (-1.0, -1.0)
                    sample_n = min(200, len(df2))
                    for col_idx in range(df2.shape[1]):
                        s = df2.iloc[:sample_n, col_idx].astype(str)
                        url_ratio = float(s.str.contains(url_pattern).mean())
                        mean_len = float(s.str.len().mean())
                        score = (1.0 - url_ratio, mean_len)
                        if score > best_score:
                            best_score = score
                            best_idx = col_idx
                    self.text_column = f"__col_{best_idx}"
                    texts_series = df2.iloc[:, best_idx]
                    self.texts = texts_series.dropna().astype(str).tolist()
                    logger.warning(
                        f"Column '{text_column}' not found and no common alternatives present in {self.csv_path.name}; "
                        f"assuming headerless file and using column index {best_idx} as text."
                    )
                    if max_texts is not None and len(self.texts) > max_texts:
                        self.texts = random.sample(self.texts, max_texts)
                    logger.info(
                        f"📝 ReferenceTextDataset initialized with {len(self.texts)} texts from {csv_path} "
                        f"(column='{self.text_column}', headerless)"
                    )
                    return
                else:
                    raise ValueError(
                        f"Column '{text_column}' not found in CSV and no common alternatives present. "
                        f"Available columns: {list(df.columns)}"
                    )
        else:
            self.text_column = text_column

        self.texts = df[self.text_column].dropna().astype(str).tolist()

        if max_texts is not None and len(self.texts) > max_texts:
            self.texts = random.sample(self.texts, max_texts)

        logger.info(
            f"📝 ReferenceTextDataset initialized with {len(self.texts)} texts from {csv_path} "
            f"(column='{self.text_column}')"
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> str:
        return self.texts[idx]


def create_reference_dataloaders(
    image_data_dir: str,
    text_csv_path: str,
    batch_size: int = 64,
    num_workers: int = 8,
    image_transforms: Optional[transforms.Compose] = None,
    max_images: Optional[int] = None,
    max_texts: Optional[int] = None,
    text_column: str = 'title',
    shuffle: bool = True,
    drop_last: bool = True,
    max_classes: Optional[int] = None,
    imagenet_mode: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    if image_transforms is None:
        from .loaders import get_clip_transforms
        clip_transforms = get_clip_transforms()
        image_transforms = clip_transforms['val']

    image_dataset = ReferenceImageDataset(
        data_dir=image_data_dir,
        transform=image_transforms,
        max_images=max_images,
        max_classes=max_classes,
        imagenet_mode=imagenet_mode,
    )

    text_dataset = ReferenceTextDataset(
        csv_path=text_csv_path,
        text_column=text_column,
        max_texts=max_texts,
    )

    image_dataloader = DataLoader(
        image_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
    )

    text_dataloader = DataLoader(
        text_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
    )

    logger.info(f"🔄 Created reference dataloaders:")
    logger.info(f"   - Image batches: {len(image_dataloader)} (batch_size={batch_size})")
    logger.info(f"   - Text batches: {len(text_dataloader)} (batch_size={batch_size})")

    return image_dataloader, text_dataloader


def create_infinite_reference_dataloaders(
    image_data_dir: str,
    text_csv_path: str,
    batch_size: int = 64,
    num_workers: int = 8,
    image_transforms: Optional[transforms.Compose] = None,
    max_images: Optional[int] = None,
    max_texts: Optional[int] = None,
    text_column: str = 'title',
    max_classes: Optional[int] = None,
    imagenet_mode: bool = False,
) -> Tuple[Any, Any]:
    image_loader, text_loader = create_reference_dataloaders(
        image_data_dir=image_data_dir,
        text_csv_path=text_csv_path,
        batch_size=batch_size,
        num_workers=num_workers,
        image_transforms=image_transforms,
        max_images=max_images,
        max_texts=max_texts,
        text_column=text_column,
        shuffle=True,
        drop_last=True,
        max_classes=max_classes,
        imagenet_mode=imagenet_mode,
    )

    def infinite_iterator(dataloader):
        while True:
            for batch in dataloader:
                yield batch

    image_iterator = infinite_iterator(image_loader)
    text_iterator = infinite_iterator(text_loader)

    logger.info("♾️ Created infinite reference iterators for continuous KD")

    return image_iterator, text_iterator


def get_reference_dataset_stats(
    image_data_dir: str,
    text_csv_path: str,
    max_classes: Optional[int] = None,
    imagenet_mode: bool = False,
) -> Dict[str, Any]:
    stats = {}

    try:
        from .loaders import get_clip_transforms
        clip_transforms = get_clip_transforms()

        image_dataset = ReferenceImageDataset(
            image_data_dir,
            transform=clip_transforms['val'],
            max_classes=max_classes,
            imagenet_mode=imagenet_mode
        )
        stats['num_images'] = len(image_dataset)

        if image_dataset.imagenet_mode and image_dataset.class_info:
            stats['num_classes'] = len(image_dataset.class_info)
            stats['imagenet_mode'] = True
            stats['class_info'] = dict(list(image_dataset.class_info.items())[:10])  # First 10 classes
            stats['avg_images_per_class'] = sum(image_dataset.class_info.values()) / len(image_dataset.class_info)
        else:
            stats['imagenet_mode'] = False

    except Exception as e:
        stats['num_images'] = 0
        stats['image_error'] = str(e)

    try:
        text_dataset = ReferenceTextDataset(text_csv_path)
        stats['num_texts'] = len(text_dataset)

        if len(text_dataset) > 0:
            sample_size = min(5, len(text_dataset))
            sample_indices = random.sample(range(len(text_dataset)), sample_size)
            stats['sample_texts'] = [text_dataset[i] for i in sample_indices]
        else:
            stats['sample_texts'] = []
    except Exception as e:
        stats['num_texts'] = 0
        stats['text_error'] = str(e)

    return stats


def verify_imagenet_setup(image_data_dir: str, max_classes: Optional[int] = 5) -> None:
    print(f"🔍 Verifying ImageNet-1k setup at: {image_data_dir}")

    try:
        from .loaders import get_clip_transforms
        clip_transforms = get_clip_transforms()

        dataset = ReferenceImageDataset(
            image_data_dir,
            transform=clip_transforms['val'],
            max_classes=max_classes,
            imagenet_mode=True
        )

        print(f"✅ Successfully loaded ImageNet dataset:")
        print(f"   - Total images: {len(dataset)}")
        print(f"   - Total classes: {len(dataset.class_info)}")
        print(f"   - Sample classes: {list(dataset.class_info.keys())[:5]}")

        print(f"\n🖼️ Testing image loading:")
        for i in range(min(3, len(dataset))):
            try:
                img = dataset[i]
                print(f"   - Image {i}: {img.shape} (dtype: {img.dtype})")
            except Exception as e:
                print(f"   - Image {i}: Failed to load - {e}")

        print(f"\n🔄 Testing dataloader creation:")
        from torch.utils.data import DataLoader
        loader = DataLoader(dataset, batch_size=4, shuffle=True)
        batch = next(iter(loader))
        print(f"   - Batch shape: {batch.shape}")
        print(f"   - Batch dtype: {batch.dtype}")

        print(f"\n🎉 ImageNet-1k setup verification complete!")

    except Exception as e:
        print(f"❌ ImageNet setup verification failed: {e}")
        print(f"\n💡 Troubleshooting tips:")
        print(f"   - Ensure path exists: {image_data_dir}")
        print(f"   - Check ImageNet structure: should have class folders like n01440764/, n01443537/, etc.")
        print(f"   - Verify images are in supported formats: .jpg, .jpeg, .png")
        raise
