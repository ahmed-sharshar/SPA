from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import hashlib
import urllib.request
import zipfile

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision.transforms as T


TINY_MEAN = (0.4802, 0.4481, 0.3975)
TINY_STD = (0.2302, 0.2265, 0.2262)

NUM_CLASSES = 200
CLASSES_PER_TASK = 10
TASKS: List[List[int]] = [
    list(range(i, i + CLASSES_PER_TASK))
    for i in range(0, NUM_CLASSES, CLASSES_PER_TASK)
]

DATASET_DIRNAME = "tiny-imagenet-200"
ZIP_NAME = "tiny-imagenet-200.zip"
ZIP_MD5 = "90528d7ca1a48142e341f4ef8d21d0de"
DOWNLOAD_URLS = (
    "http://cs231n.stanford.edu/tiny-imagenet-200.zip",
    "https://zenodo.org/records/10720917/files/tiny-imagenet-200.zip?download=1",
)


@dataclass
class TaskSplit:
    task_id: int
    classes: List[int]
    train_loader: DataLoader
    test_loader: DataLoader


class TinyImageNetTensorTwice(Dataset):
    """
    Tiny ImageNet dataset wrapper matching this project's CL dataloader API.

    Train:
      returns (x_aug, x_plain, y, idx)
    Test/val:
      returns (x_norm, y)
    """

    def __init__(
        self,
        samples: Sequence[Tuple[Path, int]],
        train: bool,
        tensor_train_aug,
        tensor_test_norm,
    ):
        self.samples = list(samples)
        self.train_mode = train
        self.tensor_train_aug = tensor_train_aug
        self.tensor_test_norm = tensor_test_norm
        self._to_tensor = T.ToTensor()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, y = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            x_plain = self._to_tensor(img)

        if self.train_mode:
            x_aug = self.tensor_train_aug(x_plain)
            return x_aug, x_plain, y, idx

        x = self.tensor_test_norm(x_plain)
        return x, y


def _md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dst: Path) -> None:
    print(f"[TinyImageNet] Downloading {url}")
    with urllib.request.urlopen(url) as response, dst.open("wb") as f:
        total = response.headers.get("Content-Length")
        total = int(total) if total is not None else None
        seen = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            seen += len(chunk)
            if total:
                pct = 100.0 * seen / total
                print(f"\r[TinyImageNet] {seen / (1024 ** 2):.1f} MiB / {total / (1024 ** 2):.1f} MiB ({pct:.1f}%)", end="")
        if total:
            print()


def _ensure_downloaded(root: str) -> Path:
    root_path = Path(root).expanduser().resolve()
    dataset_dir = root_path / DATASET_DIRNAME
    if (dataset_dir / "train").is_dir() and (dataset_dir / "val" / "val_annotations.txt").is_file():
        return dataset_dir

    root_path.mkdir(parents=True, exist_ok=True)
    zip_path = root_path / ZIP_NAME

    if not zip_path.is_file() or _md5(zip_path) != ZIP_MD5:
        tmp_path = zip_path.with_suffix(".zip.tmp")
        if tmp_path.exists():
            tmp_path.unlink()

        last_error = None
        for url in DOWNLOAD_URLS:
            try:
                _download_file(url, tmp_path)
                if _md5(tmp_path) != ZIP_MD5:
                    raise RuntimeError("downloaded file md5 mismatch")
                tmp_path.replace(zip_path)
                break
            except Exception as e:
                last_error = e
                if tmp_path.exists():
                    tmp_path.unlink()
        else:
            raise RuntimeError(f"Could not download Tiny ImageNet: {last_error}")

    print(f"[TinyImageNet] Extracting {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root_path)

    if not dataset_dir.is_dir():
        raise RuntimeError(f"Tiny ImageNet extraction failed; missing {dataset_dir}")
    return dataset_dir


def _load_class_mapping(dataset_dir: Path) -> Dict[str, int]:
    wnids_path = dataset_dir / "wnids.txt"
    if wnids_path.is_file():
        wnids = [line.strip() for line in wnids_path.read_text().splitlines() if line.strip()]
    else:
        wnids = sorted(p.name for p in (dataset_dir / "train").iterdir() if p.is_dir())

    if len(wnids) != NUM_CLASSES:
        raise RuntimeError(f"Expected {NUM_CLASSES} Tiny ImageNet classes, found {len(wnids)}")
    return {wnid: i for i, wnid in enumerate(wnids)}


def _load_train_samples(dataset_dir: Path, class_to_idx: Dict[str, int]) -> List[Tuple[Path, int]]:
    samples: List[Tuple[Path, int]] = []
    train_dir = dataset_dir / "train"
    for wnid, label in class_to_idx.items():
        images_dir = train_dir / wnid / "images"
        if not images_dir.is_dir():
            raise RuntimeError(f"Missing Tiny ImageNet train image dir: {images_dir}")
        for path in sorted(images_dir.glob("*.JPEG")):
            samples.append((path, label))
    return samples


def _load_val_samples(dataset_dir: Path, class_to_idx: Dict[str, int]) -> List[Tuple[Path, int]]:
    val_dir = dataset_dir / "val"
    annotations = val_dir / "val_annotations.txt"
    samples: List[Tuple[Path, int]] = []

    for line in annotations.read_text().splitlines():
        if not line.strip():
            continue
        image_name, wnid, *_ = line.split("\t")
        if wnid not in class_to_idx:
            continue
        image_path = val_dir / "images" / image_name
        samples.append((image_path, class_to_idx[wnid]))

    return sorted(samples, key=lambda item: item[0].name)


def _build_tensor_transforms():
    tensor_train_aug = T.Compose([
        T.RandomCrop(64, padding=8),
        T.RandomHorizontalFlip(),
        T.Normalize(TINY_MEAN, TINY_STD),
    ])
    tensor_test_norm = T.Compose([
        T.Normalize(TINY_MEAN, TINY_STD),
    ])
    return tensor_train_aug, tensor_test_norm


def _subset_indices_by_classes(labels: torch.Tensor, allowed: List[int]) -> torch.Tensor:
    mask = torch.zeros_like(labels, dtype=torch.bool)
    for c in allowed:
        mask |= labels == c
    return torch.nonzero(mask, as_tuple=False).squeeze(1)


def build_splits_and_transforms(root: str, num_workers: int, batch_size: int):
    dataset_dir = _ensure_downloaded(root)
    class_to_idx = _load_class_mapping(dataset_dir)
    tensor_train_aug, tensor_test_norm = _build_tensor_transforms()

    train_samples = _load_train_samples(dataset_dir, class_to_idx)
    val_samples = _load_val_samples(dataset_dir, class_to_idx)

    full_train = TinyImageNetTensorTwice(
        samples=train_samples,
        train=True,
        tensor_train_aug=tensor_train_aug,
        tensor_test_norm=tensor_test_norm,
    )
    full_test = TinyImageNetTensorTwice(
        samples=val_samples,
        train=False,
        tensor_train_aug=tensor_train_aug,
        tensor_test_norm=tensor_test_norm,
    )

    train_targets = torch.tensor([label for _, label in train_samples], dtype=torch.long)
    test_targets = torch.tensor([label for _, label in val_samples], dtype=torch.long)

    splits: List[TaskSplit] = []
    for t, cls in enumerate(TASKS):
        tr_idx = _subset_indices_by_classes(train_targets, cls)
        te_idx = _subset_indices_by_classes(test_targets, cls)

        train_ds = Subset(full_train, tr_idx)
        test_ds = Subset(full_test, te_idx)

        tr_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )
        te_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        splits.append(TaskSplit(task_id=t, classes=cls, train_loader=tr_loader, test_loader=te_loader))

    return splits, tensor_train_aug, tensor_test_norm
