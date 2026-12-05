"""Dataset implementations for continual learning experiments."""

from typing import Dict, Any, Tuple, Optional, List, Callable
import logging
from pathlib import Path
import json
from io import BytesIO

import torch
from torch.utils.data import Dataset
import torchvision
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)

DATASET_CONFIGS = {
    "aircraft": {
        "name": "Aircraft",
        "path": "fgvc-aircraft-2013b",
        "num_classes": 100,
        "task_type": "classification",
        "image_dir": "data/images",
        "splits_dir": "data",
    },
    "caltech101": {
        "name": "Caltech101",
        "path": "caltech-101",
        "num_classes": 101,
        "task_type": "classification",
        "image_dir": "101_ObjectCategories",
        "splits_dir": None,
    },
    "dtd": {
        "name": "DTD",
        "path": "dtd",
        "num_classes": 47,
        "task_type": "classification",
        "image_dir": "images",
        "splits_dir": "labels",
    },
    "eurosat": {
        "name": "EuroSAT",
        "path": "eurosat",
        "num_classes": 10,
        "task_type": "classification",
        "image_dir": "2750",
        "splits_dir": None,
    },
    "flowers102": {
        "name": "Flowers102",
        "path": "flowers-102",
        "num_classes": 102,
        "task_type": "classification",
        "image_dir": "jpg",
        "splits_dir": None,
    },
    "flowers": {
        "name": "Flowers102",
        "path": "flowers-102",
        "num_classes": 102,
        "task_type": "classification",
        "image_dir": "jpg",
        "splits_dir": None,
    },
    "food": {
        "name": "Food101",
        "path": "food-101",
        "num_classes": 101,
        "task_type": "classification",
        "image_dir": "images",
        "splits_dir": "meta",
    },
    "mnist": {
        "name": "MNIST",
        "path": "MNIST",
        "num_classes": 10,
        "task_type": "classification",
        "torchvision": True,
    },
    "oxfordpet": {
        "name": "OxfordPet",
        "path": "oxford-iiit-pet",
        "num_classes": 37,
        "task_type": "classification",
        "image_dir": "images",
        "splits_dir": "annotations",
    },
    "stanfordcars": {
        "name": "StanfordCars",
        "path": "stanford_cars",
        "num_classes": 196,
        "task_type": "classification",
        "image_dir": "cars_train",
        "splits_dir": None,
    },
    "sun397": {
        "name": "SUN397",
        "path": "SUN397",
        "num_classes": 397,
        "task_type": "classification",
        "torchvision": False,
    },
    "covid-19": {
        "name": "COVID19",
        "path": "covid-19",
        "num_classes": 4,
        "task_type": "classification",
        "image_dir": "",
        "splits_dir": None,
    },
    "covid19": {
        "name": "COVID19",
        "path": "covid-19",
        "num_classes": 4,
        "task_type": "classification",
        "image_dir": "",
        "splits_dir": None,
    },
    "nct-100k": {
        "name": "NCT100K",
        "path": "nct-100k",
        "num_classes": 9,
        "task_type": "classification",
        "image_dir": "",
        "splits_dir": None,
    },
    "nct100k": {
        "name": "NCT100K",
        "path": "nct-100k",
        "num_classes": 9,
        "task_type": "classification",
        "image_dir": "",
        "splits_dir": None,
    },
    "sem": {
        "name": "SEM",
        "path": "sem",
        "num_classes": 0,
        "task_type": "classification",
        "image_dir": "",
        "splits_dir": None,
    },
    "kather_texture": {
        "name": "KatherTexture",
        "path": "kather_texture",
        "num_classes": 8,
        "task_type": "classification",
        "image_dir": "",
        "splits_dir": None,
    },
    "kathertexture": {
        "name": "KatherTexture",
        "path": "kather_texture",
        "num_classes": 8,
        "task_type": "classification",
        "image_dir": "",
        "splits_dir": None,
    },
}


def get_dataset_info(dataset_name: str) -> Dict[str, Any]:
    return DATASET_CONFIGS.get(dataset_name.lower(), {})


class VLMDataset(Dataset):
    ROBUST_IMAGE_LOADING = True
    MAX_LOADING_ATTEMPTS = 5

    def __init__(
        self,
        root_dir: str,
        dataset_name: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        robust_loading: Optional[bool] = None,
        sampling_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.dataset_name = dataset_name.lower()
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.robust_loading = robust_loading if robust_loading is not None else self.ROBUST_IMAGE_LOADING
        self.sampling_config: Dict[str, Any] = sampling_config or {}

        self.config = get_dataset_info(self.dataset_name)
        if not self.config:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        self.dataset_path = self.root_dir / self.config["path"]

        self.samples = []
        self.class_names = []
        self.class_to_idx = {}

        self._load_dataset()

        logger.info(f"Loaded {self.dataset_name} {split} split: {len(self.samples)} samples, {len(self.class_names)} classes")

    def _load_dataset(self) -> None:
        if self.config.get("torchvision", False):
            self._load_torchvision_dataset()
        else:
            self._load_custom_dataset()

    def _load_torchvision_dataset(self) -> None:
        if self.dataset_name == "mnist":
            dataset = torchvision.datasets.MNIST(
                root=self.root_dir,
                train=(self.split == "train"),
                download=True
            )
            self.class_names = [str(i) for i in range(10)]
        else:
            raise ValueError(f"Unknown torchvision dataset: {self.dataset_name}")

        self._torchvision_dataset = dataset
        targets = getattr(dataset, "targets", None)
        if targets is None:
            targets_list = [int(dataset[i][1]) for i in range(len(dataset))]
        else:
            try:
                targets_list = targets.tolist() if isinstance(targets, torch.Tensor) else list(targets)
            except Exception:
                targets_list = [int(dataset[i][1]) for i in range(len(dataset))]

        self.samples = [(i, int(targets_list[i])) for i in range(len(targets_list))]

        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

    def _try_load_zhou_split_json(self) -> bool:
        if not self.dataset_path.exists():
            return False

        config_name = self.config.get("name")
        preferred_path = (
            self.dataset_path / f"split_zhou_{config_name}.json"
            if isinstance(config_name, str) and config_name
            else None
        )

        candidates: List[Path] = []
        if preferred_path is not None:
            candidates.append(preferred_path)
        for p in sorted(self.dataset_path.glob("split_zhou_*.json")):
            if p not in candidates:
                candidates.append(p)

        json_path = next((p for p in candidates if p.exists()), None)
        if json_path is None:
            return False

        split_key = "train" if self.split == "train" else ("val" if self.split == "val" else "test")

        try:
            with json_path.open("r") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning("Zhou split: failed to read %s (%s); falling back", json_path, e)
            return False

        if not isinstance(data, dict):
            logger.warning(
                "Zhou split: invalid JSON in %s (top-level must be dict); falling back",
                json_path,
            )
            return False

        split_list = data.get(split_key)
        if not isinstance(split_list, list):
            logger.warning(
                "Zhou split: missing/invalid split '%s' in %s; falling back",
                split_key,
                json_path,
            )
            return False

        idx_to_name: Dict[int, str] = {}
        for k in ("train", "val", "test"):
            entries = data.get(k)
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not (isinstance(entry, list) and len(entry) >= 3):
                    continue
                _, cls_idx, cls_name = entry[:3]
                if isinstance(cls_idx, int) and isinstance(cls_name, str):
                    idx_to_name[cls_idx] = cls_name

        if not idx_to_name:
            logger.warning("Zhou split: no class metadata found in %s; falling back", json_path)
            return False

        max_idx = max(idx_to_name)
        class_names: List[str] = [idx_to_name.get(i, f"class_{i}") for i in range(max_idx + 1)]

        image_dir = self.config.get("image_dir", "")
        images_dir = self.dataset_path / image_dir if isinstance(image_dir, str) and image_dir else self.dataset_path

        samples: List[Tuple[str, int]] = []
        missing_files = 0
        invalid_rows = 0

        for entry in split_list:
            if not (isinstance(entry, list) and len(entry) >= 2):
                invalid_rows += 1
                continue
            rel_path, cls_idx = entry[0], entry[1]
            if not isinstance(rel_path, str) or not isinstance(cls_idx, int):
                invalid_rows += 1
                continue

            img_path = images_dir / rel_path
            if not img_path.exists():
                alt = self.dataset_path / rel_path
                if alt.exists():
                    img_path = alt
                else:
                    missing_files += 1
                    continue

            samples.append((str(img_path), int(cls_idx)))

        if not samples:
            logger.warning(
                "Zhou split: 0 usable samples from %s (split=%s, missing=%d, invalid=%d); falling back",
                json_path,
                split_key,
                missing_files,
                invalid_rows,
            )
            return False

        sampling_cfg = self.sampling_config or {}
        use_subset = bool(sampling_cfg.get("use_subset", False))
        default_fraction = float(sampling_cfg.get("fraction", 1.0))
        split_fraction_map = {
            "train": float(sampling_cfg.get("train_fraction", default_fraction)),
            "val": float(sampling_cfg.get("val_fraction", default_fraction)),
            "test": float(sampling_cfg.get("test_fraction", default_fraction)),
        }
        fraction = split_fraction_map.get(split_key, 1.0)

        if use_subset and 0.0 < fraction < 1.0:
            samples = self._balanced_subsample_samples(samples, fraction=fraction, seed=42)

        self.class_names = class_names
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.samples = samples

        logger.info(
            "Using Zhou split %s for %s (%s): %d samples, %d classes",
            json_path.name,
            self.dataset_name,
            split_key,
            len(self.samples),
            len(self.class_names),
        )
        return True

    def _load_custom_dataset(self) -> None:
        if self._try_load_zhou_split_json():
            return

        if self.dataset_name == "aircraft":
            self._load_aircraft()
        elif self.dataset_name == "caltech101":
            self._load_caltech101()
        elif self.dataset_name == "dtd":
            self._load_dtd()
        elif self.dataset_name == "eurosat":
            self._load_eurosat()
        elif self.dataset_name in ["flowers", "flowers102"]:
            self._load_flowers()
        elif self.dataset_name == "food":
            self._load_food()
        elif self.dataset_name == "oxfordpet":
            self._load_oxfordpet()
        elif self.dataset_name == "stanfordcars":
            self._load_stanfordcars()
        elif self.dataset_name == "sun397":
            self._load_sun397()
        elif self.dataset_name in ["covid-19", "covid19"]:
            self._load_covid19()
        elif self.dataset_name in ["nct-100k", "nct100k"]:
            self._load_nct100k()
        elif self.dataset_name == "sem":
            self._load_sem()
        elif self.dataset_name in ["kather_texture", "kathertexture"]:
            self._load_kathertexture()
        else:
            raise ValueError(f"Unknown custom dataset: {self.dataset_name}")

    def _load_aircraft(self) -> None:
        images_dir = self.dataset_path / self.config["image_dir"]

        classes_file = self.dataset_path / "data" / "variants.txt"
        if classes_file.exists():
            with open(classes_file, "r") as f:
                self.class_names = [line.strip() for line in f.readlines()]
        else:
            self.class_names = sorted([d.name for d in images_dir.iterdir() if d.is_dir()])

        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        splits_dir = self.dataset_path / "data"

        if self.split == "train":
            from pathlib import Path as _Path

            split_files: List[_Path] = []

            trainval_file = splits_dir / "images_variant_trainval.txt"
            if trainval_file.exists():
                logger.info("✈️ Aircraft train split: using images_variant_trainval.txt")
                split_files = [trainval_file]
            else:
                train_file = splits_dir / "images_variant_train.txt"
                val_file = splits_dir / "images_variant_val.txt"

                if train_file.exists():
                    split_files.append(train_file)
                if val_file.exists():
                    split_files.append(val_file)

                if split_files:
                    logger.info("✈️ Aircraft train split: merging train and val splits")

            if not split_files:
                fallback = splits_dir / "images_variant_train.txt"
                if fallback.exists():
                    logger.warning(
                        "✈️ Aircraft: train/val merge files not found, "
                        "falling back to images_variant_train.txt only"
                    )
                    split_files = [fallback]
                else:
                    logger.warning("✈️ Aircraft: no train split files found; dataset will be empty")
        elif self.split == "val":
            val_file = splits_dir / "images_variant_val.txt"
            if val_file.exists():
                split_files = [val_file]
            else:
                test_file = splits_dir / "images_variant_test.txt"
                if test_file.exists():
                    logger.warning(
                        "✈️ Aircraft val split file missing; using test split as validation"
                    )
                    split_files = [test_file]
                else:
                    logger.warning("✈️ Aircraft: no val/test split files found; dataset will be empty")
                    split_files = []
        else:
            test_file = splits_dir / "images_variant_test.txt"
            if test_file.exists():
                split_files = [test_file]
            else:
                logger.warning("✈️ Aircraft: no test split file found; dataset will be empty")
                split_files = []

        self.samples = []
        for split_file in split_files:
            if not split_file.exists():
                continue
            with split_file.open("r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    img_name = parts[0] + ".jpg"
                    class_name = " ".join(parts[1:])
                    img_path = images_dir / img_name
                    if img_path.exists() and class_name in self.class_to_idx:
                        self.samples.append((str(img_path), self.class_to_idx[class_name]))

    def _load_caltech101(self) -> None:
        images_dir = self.dataset_path / self.config["image_dir"]

        class_dirs = [d for d in images_dir.iterdir() if d.is_dir() and d.name != "BACKGROUND_Google"]
        self.class_names = sorted([d.name for d in class_dirs])
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        all_samples = []
        for class_dir in class_dirs:
            class_name = class_dir.name
            if class_name in self.class_to_idx:
                class_idx = self.class_to_idx[class_name]
                for img_file in class_dir.glob("*.jpg"):
                    all_samples.append((str(img_file), class_idx))

        np.random.seed(42)
        np.random.shuffle(all_samples)
        split_idx = int(0.8 * len(all_samples))

        if self.split == "train":
            self.samples = all_samples[:split_idx]
        else:
            self.samples = all_samples[split_idx:]

    def _load_dtd(self) -> None:
        images_dir = self.dataset_path / self.config["image_dir"]
        labels_dir = self.dataset_path / self.config["splits_dir"]

        self.class_names = sorted([d.name for d in images_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        if self.split == "train":
            split_files = [labels_dir / "train1.txt", labels_dir / "val1.txt"]
            logger.info("🧶 DTD train split: merging train1.txt and val1.txt")
        elif self.split == "val":
            split_files = [labels_dir / "val1.txt"]
        else:
            split_files = [labels_dir / "test1.txt"]

        self.samples = []
        for split_file in split_files:
            if not split_file.exists():
                continue
            with split_file.open("r") as f:
                for line in f:
                    img_name = line.strip()
                    if not img_name:
                        continue
                    class_name = img_name.split("/")[0]
                    img_path = images_dir / img_name
                    if img_path.exists() and class_name in self.class_to_idx:
                        self.samples.append((str(img_path), self.class_to_idx[class_name]))

    def _load_eurosat(self) -> None:
        images_dir = self.dataset_path / self.config["image_dir"]

        class_dirs = [d for d in images_dir.iterdir() if d.is_dir()]
        self.class_names = sorted([d.name for d in class_dirs])
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        all_samples = []
        for class_dir in class_dirs:
            class_name = class_dir.name
            if class_name in self.class_to_idx:
                class_idx = self.class_to_idx[class_name]
                for img_file in class_dir.glob("*.jpg"):
                    all_samples.append((str(img_file), class_idx))

        np.random.seed(42)
        np.random.shuffle(all_samples)
        split_idx = int(0.8 * len(all_samples))

        if self.split == "train":
            self.samples = all_samples[:split_idx]
        else:
            self.samples = all_samples[split_idx:]

    def _load_flowers(self) -> None:
        images_dir = self.dataset_path / self.config["image_dir"]

        if not images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {images_dir}")

        labels_file = self.dataset_path / "imagelabels.mat"
        setid_file = self.dataset_path / "setid.mat"

        if not labels_file.exists() or not setid_file.exists():
            raise FileNotFoundError(
                f"Required .mat files not found for Flowers102 dataset. "
                f"Expected: {labels_file} and {setid_file}"
            )

        try:
            import scipy.io
            labels_data = scipy.io.loadmat(str(labels_file))
            setid_data = scipy.io.loadmat(str(setid_file))

            labels = labels_data['labels'][0] - 1
            total_images = len(labels)

            train_ids = setid_data['trnid'][0] - 1
            val_ids = setid_data['valid'][0] - 1
            test_ids = setid_data['tstid'][0] - 1

            expected_total = 8189
            if total_images != expected_total:
                logger.warning(
                    f"🌸 Flowers102: Expected {expected_total} labels, got {total_images}. "
                    f"Dataset may be incomplete or corrupted."
                )

            expected_train, expected_val, expected_test = 1020, 1020, 6149
            if len(train_ids) != expected_train:
                logger.warning(f"🌸 Flowers102: Expected {expected_train} train samples, got {len(train_ids)}")
            if len(val_ids) != expected_val:
                logger.warning(f"🌸 Flowers102: Expected {expected_val} val samples, got {len(val_ids)}")
            if len(test_ids) != expected_test:
                logger.warning(f"🌸 Flowers102: Expected {expected_test} test samples, got {len(test_ids)}")

            oxford_flowers_102_names = [
                "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea", "english marigold",
                "tiger lily", "moon orchid", "bird of paradise", "monkshood", "globe thistle",
                "snapdragon", "colt's foot", "king protea", "spear thistle", "yellow iris",
                "globe-flower", "purple coneflower", "peruvian lily", "balloon flower", "giant white arum lily",
                "fire lily", "pincushion flower", "fritillary", "red ginger", "grape hyacinth",
                "corn poppy", "prince of wales feathers", "stemless gentian", "artichoke", "sweet william",
                "carnation", "garden phlox", "love in the mist", "mexican aster", "alpine sea holly",
                "ruby-lipped cattleya", "cape flower", "great masterwort", "siam tulip", "lenten rose",
                "barbeton daisy", "daffodil", "sword lily", "poinsettia", "bolero deep blue",
                "wallflower", "marigold", "buttercup", "oxeye daisy", "common dandelion",
                "petunia", "wild pansy", "primula", "sunflower", "pelargonium",
                "bishop of llandaff", "gaura", "geranium", "orange dahlia", "pink-yellow dahlia",
                "cautleya spicata", "japanese anemone", "black-eyed susan", "silverbush", "californian poppy",
                "osteospermum", "spring crocus", "bearded iris", "windflower", "tree poppy",
                "gazania", "azalea", "water lily", "rose", "thorn apple",
                "morning glory", "passion flower", "lotus", "toad lily", "anthurium",
                "frangipani", "clematis", "hibiscus", "columbine", "desert-rose",
                "tree mallow", "magnolia", "cyclamen", "watercress", "canna lily",
                "hippeastrum", "bee balm", "ball moss", "foxglove", "bougainvillea",
                "camellia", "mallow", "mexican petunia", "bromelia", "blanket flower",
                "trumpet creeper", "blackberry lily"
            ]

            if len(oxford_flowers_102_names) != 102:
                raise ValueError(f"Expected 102 flower class names, got {len(oxford_flowers_102_names)}")

            self.class_names = oxford_flowers_102_names
            self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

            logger.info(f"🌸 Flowers102: Using official species names ({len(self.class_names)} classes)")

            if self.split == "train":
                selected_ids = np.concatenate([train_ids, val_ids])
                logger.info(
                    f"🌸 Flowers102 train split: merging train ({len(train_ids)}) + "
                    f"val ({len(val_ids)}) -> {len(selected_ids)} images"
                )
            elif self.split == "val":
                selected_ids = val_ids
            else:
                selected_ids = test_ids

            all_samples = []
            missing_images = []
            invalid_labels = []

            for img_idx in selected_ids:
                img_number = img_idx + 1
                img_filename = f"image_{img_number:05d}.jpg"
                img_path = images_dir / img_filename

                if not img_path.exists():
                    missing_images.append(img_filename)
                    continue

                if img_idx >= len(labels):
                    logger.warning(
                        f"🌸 Flowers102: Image index {img_idx} exceeds labels array length {len(labels)}"
                    )
                    continue

                class_idx = int(labels[img_idx])

                if not (0 <= class_idx < len(self.class_names)):
                    invalid_labels.append((img_filename, class_idx))
                    continue

                all_samples.append((str(img_path), class_idx))

            if missing_images:
                logger.warning(
                    f"🌸 Flowers102: {len(missing_images)} images missing from {self.split} split. "
                    f"First few: {missing_images[:5]}"
                )

            if invalid_labels:
                logger.warning(
                    f"🌸 Flowers102: {len(invalid_labels)} images with invalid labels. "
                    f"First few: {invalid_labels[:5]}"
                )

            expected_samples = len(selected_ids) - len(missing_images) - len(invalid_labels)
            if len(all_samples) != expected_samples:
                logger.warning(
                    f"🌸 Flowers102: Sample count mismatch. "
                    f"Expected {expected_samples}, got {len(all_samples)}"
                )

            logger.info(
                f"🌸 Flowers102: Loaded {len(all_samples)} samples for {self.split} split "
                f"({len(self.class_names)} classes)"
            )

            self.samples = all_samples

        except ImportError:
            raise ImportError("scipy is required to load Flowers102 dataset. Install with: pip install scipy")
        except Exception as e:
            raise RuntimeError(f"Failed to load Flowers102 dataset: {e}")

    def _load_food(self) -> None:
        images_dir = self.dataset_path / self.config["image_dir"]
        meta_dir = self.dataset_path / self.config["splits_dir"]

        classes_file = meta_dir / "classes.txt"
        if classes_file.exists():
            with open(classes_file, 'r') as f:
                self.class_names = [line.strip() for line in f.readlines()]
        else:
            self.class_names = sorted([d.name for d in images_dir.iterdir() if d.is_dir()])

        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        split_file = meta_dir / f"{self.split}.txt"
        if not split_file.exists() and self.split == "val":
            split_file = meta_dir / "test.txt"

        self.samples = []
        if split_file.exists():
            with open(split_file, 'r') as f:
                for line in f:
                    img_name = line.strip()
                    class_name = img_name.split('/')[0]
                    img_path = images_dir / f"{img_name}.jpg"
                    if img_path.exists() and class_name in self.class_to_idx:
                        self.samples.append((str(img_path), self.class_to_idx[class_name]))

    def _load_oxfordpet(self) -> None:
        images_dir = self.dataset_path / self.config["image_dir"]
        annotations_dir = self.dataset_path / self.config["splits_dir"]

        trainval_file = annotations_dir / "trainval.txt"
        test_file = annotations_dir / "test.txt"

        class_names_set = set()
        all_samples = []

        if trainval_file.exists():
            with open(trainval_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        img_name = parts[0]
                        class_id = int(parts[1]) - 1
                        species_id = int(parts[2]) - 1
                        breed_id = int(parts[3]) - 1

                        img_path = images_dir / f"{img_name}.jpg"
                        if img_path.exists():
                            class_name = img_name.rsplit('_', 1)[0]
                            class_names_set.add((class_id, class_name))

                            if self.split == "train":
                                all_samples.append((str(img_path), class_id))

        if test_file.exists():
            with open(test_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        img_name = parts[0]
                        class_id = int(parts[1]) - 1

                        img_path = images_dir / f"{img_name}.jpg"
                        if img_path.exists():
                            class_name = img_name.rsplit('_', 1)[0]
                            class_names_set.add((class_id, class_name))

                            if self.split in ["test", "val"]:
                                all_samples.append((str(img_path), class_id))

        sorted_classes = sorted(class_names_set, key=lambda x: x[0])
        self.class_names = [class_name for _, class_name in sorted_classes]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        self.samples = all_samples

    def _load_stanfordcars(self) -> None:
        if self.split == "train":
            image_dir_name = "cars_train"
        else:
            image_dir_name = "cars_test"

        images_dir = self.dataset_path / image_dir_name

        image_files = list(images_dir.glob("*.jpg"))

        if not image_files:
            raise FileNotFoundError(f"No images found in {images_dir}")

        cars_meta_file = self.dataset_path / "cars_meta.mat"
        if not cars_meta_file.exists():
            cars_meta_file = self.dataset_path / "devkit" / "cars_meta.mat"

        actual_class_names = None

        if cars_meta_file.exists():
            try:
                import scipy.io
                meta_data = scipy.io.loadmat(str(cars_meta_file))

                if 'class_names' in meta_data:
                    class_names_data = meta_data['class_names']
                    actual_class_names = []

                    if hasattr(class_names_data, 'flatten'):
                        for item in class_names_data.flatten():
                            if hasattr(item, 'item') and hasattr(item.item(), 'strip'):
                                actual_class_names.append(item.item().strip())
                            elif isinstance(item, str):
                                actual_class_names.append(item.strip())
                            elif hasattr(item, '__array__') and len(item) > 0:
                                actual_class_names.append(str(item[0]).strip())

                    logger.info(f"✅ Loaded {len(actual_class_names)} car class names from cars_meta.mat")

            except Exception as e:
                raise RuntimeError(f"Failed to load cars_meta.mat: {e}")

        if actual_class_names and len(actual_class_names) == 196:
            self.class_names = actual_class_names
            logger.info(f"🚗 Using actual car class names from metadata")
        else:
            raise RuntimeError("Failed to load car class names from cars_meta.mat")

        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        train_annos_file = self.dataset_path / "cars_train_annos.mat"
        if not train_annos_file.exists():
            train_annos_file = self.dataset_path / "devkit" / "cars_train_annos.mat"

        test_annos_file = self.dataset_path / "cars_test_annos_with_labels.mat"
        if not test_annos_file.exists():
            test_annos_file = self.dataset_path / "cars_test_annos_withlabels.mat"
        if not test_annos_file.exists():
            test_annos_file = self.dataset_path / "devkit" / "cars_test_annos.mat"

        all_samples = []
        if self.split == "train" and not train_annos_file.exists():
            raise FileNotFoundError(f"Required train annotation file not found. Checked: {train_annos_file}")
        elif self.split in ["test", "val"] and not test_annos_file.exists():
            raise FileNotFoundError(f"Required test annotation file not found. Checked: {test_annos_file}")

        try:
            import scipy.io

            if self.split == "train":
                logger.info(f"📋 Loading train annotations from {train_annos_file}")
                annos = scipy.io.loadmat(str(train_annos_file))
                annotations = annos['annotations'][0]

                for anno in annotations:
                    try:
                        if len(anno) >= 6:
                            anno_tuple = tuple(anno)
                            bbox_x1, bbox_y1, bbox_x2, bbox_y2, class_id, fname = anno_tuple[:6]

                            def extract_scalar(field):
                                """Extract scalar value from various numpy array formats."""
                                if hasattr(field, 'ndim') and field.ndim == 0:
                                    return field.item()
                                elif hasattr(field, 'item'):
                                    return field.item()
                                elif hasattr(field, 'flatten') and len(field.flatten()) > 0:
                                    return field.flatten()[0]
                                elif hasattr(field, '__getitem__'):
                                    try:
                                        if hasattr(field, '__len__') and len(field) > 0:
                                            if hasattr(field[0], '__getitem__') and hasattr(field[0], '__len__') and len(field[0]) > 0:
                                                return field[0][0]
                                            else:
                                                return field[0]
                                        else:
                                            return field
                                    except (IndexError, TypeError):
                                        return field
                                else:
                                    return field

                            def extract_string(field):
                                """Extract string value from various numpy array formats."""
                                if hasattr(field, 'ndim') and field.ndim == 0:
                                    return str(field.item())
                                elif hasattr(field, 'item'):
                                    return str(field.item())
                                elif hasattr(field, 'flatten') and len(field.flatten()) > 0:
                                    return str(field.flatten()[0])
                                elif hasattr(field, '__getitem__'):
                                    try:
                                        if hasattr(field, '__len__') and len(field) > 0:
                                            return str(field[0])
                                        else:
                                            return str(field)
                                    except (IndexError, TypeError):
                                        return str(field)
                                else:
                                    return str(field)

                            class_idx = int(extract_scalar(class_id)) - 1
                            filename = extract_string(fname)

                            img_path = images_dir / filename
                            if img_path.exists() and 0 <= class_idx < len(self.class_names):
                                all_samples.append((str(img_path), class_idx))
                            elif not (0 <= class_idx < len(self.class_names)):
                                raise ValueError(f"Invalid class_idx {class_idx} for {filename} (max: {len(self.class_names)-1})")
                            else:
                                raise FileNotFoundError(f"Image file not found: {img_path}")
                        else:
                            raise ValueError(f"Annotation format error: expected at least 6 fields, got {len(anno)}")
                    except Exception as e:
                        raise RuntimeError(f"Error parsing annotation: {e}")

            elif self.split in ["test", "val"]:
                logger.info(f"📋 Loading test annotations from {test_annos_file}")
                annos = scipy.io.loadmat(str(test_annos_file))
                annotations = annos['annotations'][0]

                for anno in annotations:
                    try:
                        if len(anno) >= 6:
                            anno_tuple = tuple(anno)
                            bbox_x1, bbox_y1, bbox_x2, bbox_y2, class_id, fname = anno_tuple[:6]

                            def extract_scalar(field):
                                if hasattr(field, 'ndim') and field.ndim == 0:
                                    return field.item()
                                elif hasattr(field, 'item'):
                                    return field.item()
                                elif hasattr(field, 'flatten') and len(field.flatten()) > 0:
                                    return field.flatten()[0]
                                elif hasattr(field, '__getitem__'):
                                    try:
                                        if hasattr(field, '__len__') and len(field) > 0:
                                            if hasattr(field[0], '__getitem__') and hasattr(field[0], '__len__') and len(field[0]) > 0:
                                                return field[0][0]
                                            else:
                                                return field[0]
                                        else:
                                            return field
                                    except (IndexError, TypeError):
                                        return field
                                else:
                                    return field

                            def extract_string(field):
                                if hasattr(field, 'ndim') and field.ndim == 0:
                                    return str(field.item())
                                elif hasattr(field, 'item'):
                                    return str(field.item())
                                elif hasattr(field, 'flatten') and len(field.flatten()) > 0:
                                    return str(field.flatten()[0])
                                elif hasattr(field, '__getitem__'):
                                    try:
                                        if hasattr(field, '__len__') and len(field) > 0:
                                            return str(field[0])
                                        else:
                                            return str(field)
                                    except (IndexError, TypeError):
                                        return str(field)
                                else:
                                    return str(field)

                            class_idx = int(extract_scalar(class_id)) - 1
                            filename = extract_string(fname)

                            img_path = images_dir / filename
                            if img_path.exists() and 0 <= class_idx < len(self.class_names):
                                all_samples.append((str(img_path), class_idx))
                            elif not (0 <= class_idx < len(self.class_names)):
                                raise ValueError(f"Invalid class_idx {class_idx} for {filename} (max: {len(self.class_names)-1})")
                            else:
                                raise FileNotFoundError(f"Image file not found: {img_path}")
                        elif len(anno) >= 5:
                            raise ValueError(f"Test annotations missing class labels in {test_annos_file}")
                        else:
                            raise ValueError(f"Annotation format error: expected at least 5 fields, got {len(anno)}")
                    except Exception as e:
                        raise RuntimeError(f"Error parsing test annotation: {e}")

            if not all_samples:
                raise RuntimeError(f"No valid samples loaded from .mat files for {self.split} split")

            logger.info(f"✅ Loaded StanfordCars using .mat files: {len(all_samples)} samples for {self.split}")

        except Exception as e:
            raise RuntimeError(f"Failed to load .mat files: {e}")

        self.samples = all_samples

        class_distribution = {}
        for _, class_idx in self.samples:
            class_distribution[class_idx] = class_distribution.get(class_idx, 0) + 1

        logger.info(f"📊 StanfordCars {self.split} summary:")
        logger.info(f"   Total samples: {len(self.samples)}")
        logger.info(f"   Classes used: {len(class_distribution)}/{len(self.class_names)}")
        logger.info(f"   Samples per class: {len(self.samples)/len(class_distribution):.1f} avg")

    def _load_sun397(self) -> None:
        sun397_path = self.root_dir / "SUN397"
        if not sun397_path.is_dir():
            raise FileNotFoundError(
                f"SUN397 dataset not found at expected path: {sun397_path}. "
                "Please download and extract it into './data/sun397/'."
            )

        dataset = torchvision.datasets.ImageFolder(root=str(sun397_path))

        classnames_file = sun397_path / "Classnames.txt"
        if not classnames_file.exists():
            raise FileNotFoundError(f"Required Classnames.txt not found in {sun397_path}")

        with open(classnames_file, "r") as f:
            official_class_names = [line.strip() for line in f]

        if len(official_class_names) != 397:
            raise ValueError(f"Expected 397 class names, but found {len(official_class_names)}")

        numeric_to_official_map = {
            numeric_name: official_name
            for numeric_name, official_name in zip(sorted(dataset.classes, key=int), official_class_names)
        }

        self.class_names = official_class_names
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}

        retagged_samples = []
        for img_path, numeric_idx in dataset.samples:
            numeric_class_name = dataset.classes[numeric_idx]
            official_class_name = numeric_to_official_map[numeric_class_name]
            official_idx = self.class_to_idx[official_class_name]
            retagged_samples.append((img_path, official_idx))

        generator = torch.Generator().manual_seed(42)
        total_size = len(retagged_samples)
        train_size = int(0.8 * total_size)
        val_size = int(0.1 * total_size)
        test_size = total_size - train_size - val_size

        train_indices, val_indices, test_indices = torch.utils.data.random_split(
            range(total_size), [train_size, val_size, test_size], generator=generator
        )

        if self.split == "train":
            self.samples = [retagged_samples[i] for i in train_indices]
        elif self.split == "val":
            self.samples = [retagged_samples[i] for i in val_indices]
        else:
            self.samples = [retagged_samples[i] for i in test_indices]

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image_lazy(self, idx: int) -> Tuple[Image.Image, int, str]:
        data, label = self.samples[idx]
        if isinstance(data, Image.Image):
            return data, label, "<PIL.Image>"
        elif isinstance(data, (bytes, bytearray, memoryview)):
            if isinstance(data, memoryview):
                data = data.tobytes()
            image = Image.open(BytesIO(data)).convert("RGB")
            return image, label, "<bytes>"
        else:
            image = Image.open(data).convert("RGB")
            return image, label, str(data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        lazy_type = getattr(self, "_lazy_loading_type", None)

        if not self.robust_loading:
            if self.config.get("torchvision", False):
                data, label = self.samples[idx]
                if isinstance(data, int) and hasattr(self, "_torchvision_dataset"):
                    image, _ = self._torchvision_dataset[int(data)]
                else:
                    image = data
            elif lazy_type:
                image, label, _ = self._load_image_lazy(idx)
            else:
                data, label = self.samples[idx]
                if isinstance(data, Image.Image):
                    image = data
                elif isinstance(data, (bytes, bytearray, memoryview)):
                    if isinstance(data, memoryview):
                        data = data.tobytes()
                    image = Image.open(BytesIO(data)).convert("RGB")
                else:
                    img_path = data
                    image = Image.open(img_path).convert("RGB")

            if isinstance(image, Image.Image):
                image = image.convert("RGB")

            if self.transform:
                image = self.transform(image)

            if self.target_transform:
                label = self.target_transform(label)

            return image, label

        max_attempts = self.MAX_LOADING_ATTEMPTS
        attempts = 0

        while attempts < max_attempts:
            try:
                current_idx = (idx + attempts) % len(self.samples)

                if self.config.get("torchvision", False):
                    data, label = self.samples[current_idx]
                    if isinstance(data, int) and hasattr(self, "_torchvision_dataset"):
                        image, _ = self._torchvision_dataset[int(data)]
                    else:
                        image = data
                elif lazy_type:
                    image, label, img_desc = self._load_image_lazy(current_idx)
                    image.load()
                else:
                    data, label = self.samples[current_idx]

                    try:
                        img_desc = ""
                        if isinstance(data, Image.Image):
                            image = data
                            img_desc = "<PIL.Image>"
                        elif isinstance(data, (bytes, bytearray)):
                            img_desc = "<bytes>"
                            image = Image.open(BytesIO(data)).convert("RGB")
                            image.load()
                        else:
                            img_path = data
                            img_desc = str(img_path)
                            image = Image.open(img_path).convert("RGB")
                            image.load()
                    except (OSError, IOError) as e:
                        if "truncated" in str(e).lower() or "broken" in str(e).lower():
                            logger.warning(f"🖼️  Corrupted image detected: {img_desc} - {e}")
                            raise
                        else:
                            logger.debug(f"Transient image load failure for {img_desc}: {e}")
                            raise

                if isinstance(image, Image.Image):
                    image = image.convert("RGB")

                if self.transform:
                    image = self.transform(image)

                if self.target_transform:
                    label = self.target_transform(label)

                return image, label

            except (OSError, IOError, Exception) as e:
                attempts += 1
                if attempts < max_attempts:
                    logger.debug(f"Retry {attempts}/{max_attempts} for index {current_idx}, trying next image...")
                else:
                    raise RuntimeError(f"❌ Failed to load any image after {max_attempts} attempts. Last error: {e}")

        raise RuntimeError(f"Unexpected error in __getitem__ for index {idx}")

    @staticmethod
    def _subsample_samples(
        samples: List[Tuple[str, int]],
        fraction: float,
        seed: int = 42,
    ) -> List[Tuple[str, int]]:
        import numpy as np

        if fraction <= 0.0 or fraction >= 1.0 or len(samples) <= 1:
            return samples

        num_keep = max(1, int(len(samples) * fraction))
        rng = np.random.default_rng(seed=seed)
        indices = rng.choice(len(samples), size=num_keep, replace=False)
        return [samples[i] for i in indices]

    @staticmethod
    def _balanced_subsample_samples(
        samples: List[Tuple[Any, int]],
        fraction: float,
        seed: int = 42,
    ) -> List[Tuple[Any, int]]:
        import numpy as np
        from collections import defaultdict

        if fraction <= 0.0 or fraction >= 1.0 or len(samples) <= 1:
            return samples

        by_class: Dict[int, List[int]] = defaultdict(list)
        for idx, (_, label) in enumerate(samples):
            by_class[int(label)].append(idx)

        rng = np.random.default_rng(seed=seed)
        selected_indices: List[int] = []

        for _, idxs in by_class.items():
            n = len(idxs)
            k = max(1, int(n * fraction))
            if k >= n:
                selected_indices.extend(idxs)
            else:
                selected_indices.extend(rng.choice(idxs, size=k, replace=False).tolist())

        rng.shuffle(selected_indices)
        return [samples[i] for i in selected_indices]

    def _load_covid19(self) -> None:
        images_dir = self.dataset_path

        if not images_dir.exists():
            raise FileNotFoundError(f"COVID-19 directory not found: {images_dir}")

        covid_class_mapping = {
            "COVID": "COVID-19",
            "Normal": "normal chest X-ray",
            "Viral Pneumonia": "viral pneumonia",
            "Lung_Opacity": "lung opacity",
        }

        class_dirs = [d for d in images_dir.iterdir() if d.is_dir()]
        if not class_dirs:
            raise FileNotFoundError(f"No class directories found under {images_dir}")

        class_dirs = sorted(class_dirs, key=lambda p: p.name)
        self.class_names = [covid_class_mapping.get(d.name, d.name) for d in class_dirs]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        folder_to_idx = {d.name: idx for idx, d in enumerate(class_dirs)}

        all_samples: List[Tuple[str, int]] = []
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

        for cls_dir in class_dirs:
            class_idx = folder_to_idx[cls_dir.name]

            search_root = cls_dir / "images" if (cls_dir / "images").exists() else cls_dir

            for img_file in search_root.rglob("*"):
                if not img_file.is_file():
                    continue
                if img_file.suffix.lower() not in valid_exts:
                    continue
                if "mask" in img_file.name.lower():
                    continue
                all_samples.append((str(img_file), class_idx))

        if not all_samples:
            raise ValueError(f"No valid image files found under {images_dir}")

        np.random.seed(42)
        indices = np.random.permutation(len(all_samples))
        train_end = int(0.8 * len(all_samples))

        if self.split == "train":
            split_indices = indices[:train_end]
        else:
            split_indices = indices[train_end:]

        self.samples = [all_samples[i] for i in split_indices]

        logger.info(
            f"🦠 COVID-19: Loaded {len(self.samples)} {self.split} samples "
            f"across {len(self.class_names)} classes"
        )

    def _load_nct100k(self) -> None:
        images_dir = self.dataset_path

        if not images_dir.exists():
            raise FileNotFoundError(f"NCT-CRC-HE-100K directory not found: {images_dir}")

        nct_class_mapping = {
            "ADI": "adipose tissue",
            "BACK": "background",
            "DEB": "debris and necrosis",
            "LYM": "lymphocytes",
            "MUC": "mucus",
            "MUS": "smooth muscle tissue",
            "NORM": "normal colon mucosa",
            "STR": "cancer-associated stroma",
            "TUM": "colorectal adenocarcinoma epithelium",
        }

        class_dirs = [d for d in images_dir.iterdir() if d.is_dir()]
        if not class_dirs:
            raise FileNotFoundError(f"No class directories found under {images_dir}")

        class_dirs = sorted(class_dirs, key=lambda p: p.name)
        self.class_names = [nct_class_mapping.get(d.name, d.name) for d in class_dirs]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        folder_to_idx = {d.name: idx for idx, d in enumerate(class_dirs)}

        all_samples: List[Tuple[str, int]] = []
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

        for cls_dir in class_dirs:
            class_idx = folder_to_idx[cls_dir.name]
            for img_file in cls_dir.iterdir():
                if img_file.is_file() and img_file.suffix.lower() in valid_exts:
                    all_samples.append((str(img_file), class_idx))

        if not all_samples:
            raise ValueError(f"No valid image files found under {images_dir}")

        np.random.seed(42)
        indices = np.random.permutation(len(all_samples))
        train_end = int(0.8 * len(all_samples))

        if self.split == "train":
            split_indices = indices[:train_end]
        else:
            split_indices = indices[train_end:]

        self.samples = [all_samples[i] for i in split_indices]

        logger.info(
            f"🔬 NCT-100K: Loaded {len(self.samples)} {self.split} samples "
            f"across {len(self.class_names)} classes"
        )

    def _load_sem(self) -> None:
        images_dir = self.dataset_path

        if not images_dir.exists():
            raise FileNotFoundError(f"SEM directory not found: {images_dir}")

        train_dir = images_dir / "train"
        val_dir = images_dir / "val"
        test_dir = images_dir / "test"

        has_split_dirs = train_dir.exists() or val_dir.exists()

        if has_split_dirs:
            if self.split == "train" and train_dir.exists():
                base_dir = train_dir
            elif self.split in ["val", "test"]:
                if val_dir.exists():
                    base_dir = val_dir
                elif test_dir.exists():
                    base_dir = test_dir
                else:
                    base_dir = train_dir
                    logger.warning("🔬 SEM: No val/test split found, using train data")
            else:
                base_dir = images_dir
        else:
            base_dir = images_dir

        class_dirs = [d for d in base_dir.iterdir() if d.is_dir()]
        class_dirs = [d for d in class_dirs if d.name not in {"train", "val", "test"}]

        if not class_dirs:
            raise FileNotFoundError(f"No class directories found under {base_dir}")

        class_dirs = sorted(class_dirs, key=lambda p: p.name)
        self.class_names = [d.name.replace("_", " ") for d in class_dirs]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        folder_to_idx = {d.name: idx for idx, d in enumerate(class_dirs)}

        all_samples: List[Tuple[str, int]] = []
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

        for cls_dir in class_dirs:
            class_idx = folder_to_idx[cls_dir.name]
            for img_file in cls_dir.iterdir():
                if img_file.is_file() and img_file.suffix.lower() in valid_exts:
                    all_samples.append((str(img_file), class_idx))

        if not all_samples:
            raise ValueError(f"No valid image files found under {base_dir}")

        if has_split_dirs:
            self.samples = all_samples
        else:
            np.random.seed(42)
            indices = np.random.permutation(len(all_samples))
            train_end = int(0.8 * len(all_samples))

            if self.split == "train":
                split_indices = indices[:train_end]
            else:
                split_indices = indices[train_end:]

            self.samples = [all_samples[i] for i in split_indices]

        logger.info(
            f"🔬 SEM: Loaded {len(self.samples)} {self.split} samples "
            f"across {len(self.class_names)} classes"
        )

    def _load_kathertexture(self) -> None:
        images_dir = self.dataset_path

        if not images_dir.exists():
            raise FileNotFoundError(f"Kather Texture directory not found: {images_dir}")

        nested_tiles_dir = images_dir / "Kather_texture_2016_image_tiles_5000"
        if nested_tiles_dir.exists():
            images_dir = nested_tiles_dir

        kather_class_mapping = {
            "01_TUMOR": "tumor epithelium",
            "02_STROMA": "simple stroma tissue",
            "03_COMPLEX": "complex stroma with tumor cells",
            "04_LYMPHO": "immune cells and lymphocytes",
            "05_DEBRIS": "debris and necrotic tissue",
            "06_MUCOSA": "normal mucosal glands",
            "07_ADIPOSE": "adipose fat tissue",
            "08_EMPTY": "empty background",
            "TUMOR": "tumor epithelium",
            "STROMA": "simple stroma tissue",
            "COMPLEX": "complex stroma with tumor cells",
            "LYMPHO": "immune cells and lymphocytes",
            "DEBRIS": "debris and necrotic tissue",
            "MUCOSA": "normal mucosal glands",
            "ADIPOSE": "adipose fat tissue",
            "EMPTY": "empty background",
        }

        class_dirs = [d for d in images_dir.iterdir() if d.is_dir()]
        if not class_dirs:
            raise FileNotFoundError(f"No class directories found under {images_dir}")

        class_dirs = sorted(class_dirs, key=lambda p: p.name)
        self.class_names = [kather_class_mapping.get(d.name, d.name) for d in class_dirs]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        folder_to_idx = {d.name: idx for idx, d in enumerate(class_dirs)}

        all_samples: List[Tuple[str, int]] = []
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

        for cls_dir in class_dirs:
            class_idx = folder_to_idx[cls_dir.name]
            for img_file in cls_dir.iterdir():
                if img_file.is_file() and img_file.suffix.lower() in valid_exts:
                    all_samples.append((str(img_file), class_idx))

        if not all_samples:
            raise ValueError(f"No valid image files found under {images_dir}")

        np.random.seed(42)
        indices = np.random.permutation(len(all_samples))
        train_end = int(0.8 * len(all_samples))

        if self.split == "train":
            split_indices = indices[:train_end]
        else:
            split_indices = indices[train_end:]

        self.samples = [all_samples[i] for i in split_indices]

        logger.info(
            f"🧫 Kather Texture: Loaded {len(self.samples)} {self.split} samples "
            f"across {len(self.class_names)} classes"
        )


class ContinualLearningDataset:
    def __init__(
        self,
        root_dir: str,
        dataset_sequence: List[str],
        transforms_config: Optional[Dict[str, Any]] = None,
        sampling_policies: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.root_dir = root_dir
        self.dataset_sequence = dataset_sequence
        self.transforms_config = transforms_config or {}
        self.sampling_policies: Dict[str, Dict[str, Any]] = {
            str(k).lower(): (v or {}) for k, v in (sampling_policies or {}).items()
        }

        for dataset_name in dataset_sequence:
            config = get_dataset_info(dataset_name)
            if not config:
                raise ValueError(f"Unknown dataset: {dataset_name}")

            dataset_path = Path(root_dir) / config["path"]
            if not dataset_path.exists():
                raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

        logger.info(f"Initialized continual learning with {len(dataset_sequence)} datasets")

    def get_task_dataset(
        self,
        task_id: int,
        split: str = "train",
        transform: Optional[Callable] = None,
    ) -> Tuple[VLMDataset, List[str]]:
        if task_id >= len(self.dataset_sequence):
            raise ValueError(f"Task {task_id} not in sequence of {len(self.dataset_sequence)} tasks")

        dataset_name = self.dataset_sequence[task_id]
        sampling_config = self.sampling_policies.get(str(dataset_name).lower(), {})
        dataset = VLMDataset(
            root_dir=self.root_dir,
            dataset_name=dataset_name,
            split=split,
            transform=transform,
            sampling_config=sampling_config,
        )

        return dataset, dataset.class_names

    def get_all_task_info(self) -> List[Dict[str, Any]]:
        task_info = []
        for task_id, dataset_name in enumerate(self.dataset_sequence):
            config = get_dataset_info(dataset_name)
            task_info.append({
                "task_id": task_id,
                "dataset_name": dataset_name,
                "name": config.get("name", dataset_name),
                "num_classes": config.get("num_classes", 0),
                "task_type": config.get("task_type", "classification"),
            })

        return task_info

    def __len__(self) -> int:
        return len(self.dataset_sequence)
