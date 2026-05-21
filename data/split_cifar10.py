from dataclasses import dataclass
from typing import List
import torch
from torch.utils.data import Subset, DataLoader
from torchvision.datasets import CIFAR10
import torchvision.transforms as T

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD  = (0.2470, 0.2435, 0.2616)

# Example split: 5 tasks × 2 classes each (0..9 in order)
TASKS: List[List[int]] = [list(range(i, i+2)) for i in range(0, 10, 2)]

class CIFAR10TensorTwice(CIFAR10):
    """
    Train:
      returns (x_aug, x_plain, y, idx)
    Test:
      returns (x_norm, y)
    """
    def __init__(self, root, train, download, tensor_train_aug, tensor_test_norm):
        super().__init__(root=root, train=train, download=download)
        self.tensor_train_aug = tensor_train_aug
        self.tensor_test_norm = tensor_test_norm
        self.train_mode = train
        self._to_tensor = T.Compose([T.ToTensor()])

    def __getitem__(self, idx):
        img, y = super().__getitem__(idx)  # PIL, int
        x_plain = self._to_tensor(img)     # [0,1] tensor (C,H,W)
        if self.train_mode:
            x_aug = self.tensor_train_aug(x_plain)    # aug + normalize
            return x_aug, x_plain, y, idx
        else:
            x = self.tensor_test_norm(x_plain)        # normalize only
            return x, y

@dataclass
class TaskSplit:
    task_id: int
    classes: List[int]
    train_loader: DataLoader
    test_loader: DataLoader

def _build_tensor_transforms():
    # tensor-input transforms (we already did ToTensor())
    tensor_train_aug = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    tensor_test_norm = T.Compose([
        T.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    return tensor_train_aug, tensor_test_norm

def _subset_indices_by_classes(labels: torch.Tensor, allowed: List[int]) -> torch.Tensor:
    mask = torch.zeros_like(labels, dtype=torch.bool)
    for c in allowed:
        mask |= (labels == c)
    return torch.nonzero(mask, as_tuple=False).squeeze(1)

def build_splits_and_transforms(root: str, num_workers: int, batch_size: int):
    tensor_train_aug, tensor_test_norm = _build_tensor_transforms()

    full_train = CIFAR10TensorTwice(root=root, train=True,  download=True,
                                    tensor_train_aug=tensor_train_aug, tensor_test_norm=tensor_test_norm)
    full_test  = CIFAR10TensorTwice(root=root, train=False, download=True,
                                    tensor_train_aug=tensor_train_aug, tensor_test_norm=tensor_test_norm)

    train_targets = torch.tensor(full_train.targets, dtype=torch.long)
    test_targets  = torch.tensor(full_test.targets, dtype=torch.long)

    splits: List[TaskSplit] = []
    for t, cls in enumerate(TASKS):
        tr_idx = _subset_indices_by_classes(train_targets, cls)
        te_idx = _subset_indices_by_classes(test_targets, cls)

        train_ds = Subset(full_train, tr_idx)
        test_ds  = Subset(full_test,  te_idx)

        tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True, drop_last=True)
        te_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, pin_memory=True)

        splits.append(TaskSplit(task_id=t, classes=cls, train_loader=tr_loader, test_loader=te_loader))

    return splits, tensor_train_aug, tensor_test_norm
