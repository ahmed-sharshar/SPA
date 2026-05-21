from dataclasses import dataclass
from typing import List
import torch
from torch.utils.data import Subset, DataLoader
import torchvision.transforms as T
import numpy as np

try:
    import medmnist
    from medmnist import BloodMNIST
except ImportError:
    raise ImportError("Please install medmnist: pip install medmnist")

# BloodMNIST has 8 classes. We split into 4 tasks of 2 classes.
# Classes: Basophil, Eosinophil, Erythroblast, Immature granulocytes, 
#          Lymphocyte, Monocyte, Neutrophil, Platelet.
TASKS: List[List[int]] = [list(range(i, i+2)) for i in range(0, 8, 2)]

# MedMNIST images are RGB.
# Mean/Std calculated for BloodMNIST (approximate values for normalization)
BLOOD_MEAN = (0.5, 0.5, 0.5)
BLOOD_STD  = (0.5, 0.5, 0.5)

class BloodMNISTTensorTwice(BloodMNIST):
    """
    Wrapper for BloodMNIST to support the (x_aug, x_plain, y, idx) format.
    """
    def __init__(self, split, download, tensor_train_aug, tensor_test_norm, root):
        # BloodMNIST uses 'split' arg ('train', 'val', 'test') instead of 'train=True/False'
        super().__init__(split=split, download=download, root=root, size=28)
        self.tensor_train_aug = tensor_train_aug
        self.tensor_test_norm = tensor_test_norm
        self.train_mode = (split == 'train')
        
        # We need a base transform to get it to Tensor [0,1] and resize to 32x32
        # to match the architecture (ResNet-CIFAR expects 32x32 usually).
        self._to_tensor_resize = T.Compose([
            T.Resize(32), # Resize 28 -> 32
            T.ToTensor()
        ])

    def __getitem__(self, idx):
        # MedMNIST __getitem__ returns (PIL, target)
        img, target = super().__getitem__(idx)
        
        # target in MedMNIST is often an array [label], we need scalar int
        if isinstance(target, (np.ndarray, list, torch.Tensor)):
            target = int(target[0])
            
        x_plain = self._to_tensor_resize(img) # [0,1] tensor, 32x32
        
        if self.train_mode:
            x_aug = self.tensor_train_aug(x_plain)
            return x_aug, x_plain, target, idx
        else:
            x = self.tensor_test_norm(x_plain)
            return x, target

@dataclass
class TaskSplit:
    task_id: int
    classes: List[int]
    train_loader: DataLoader
    test_loader: DataLoader

def _build_tensor_transforms():
    tensor_train_aug = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.Normalize(BLOOD_MEAN, BLOOD_STD),
    ])
    tensor_test_norm = T.Compose([
        T.Normalize(BLOOD_MEAN, BLOOD_STD),
    ])
    return tensor_train_aug, tensor_test_norm

def _subset_indices_by_classes(labels: np.ndarray, allowed: List[int]) -> torch.Tensor:
    # MedMNIST labels are (N, 1) numpy arrays
    labels = labels.squeeze()
    mask = np.zeros_like(labels, dtype=bool)
    for c in allowed:
        mask |= (labels == c)
    return torch.from_numpy(np.nonzero(mask)[0])

def build_splits_and_transforms(root: str, num_workers: int, batch_size: int):
    tensor_train_aug, tensor_test_norm = _build_tensor_transforms()

    # Load Full Datasets
    full_train = BloodMNISTTensorTwice(root=root, split='train', download=True,
                                       tensor_train_aug=tensor_train_aug, 
                                       tensor_test_norm=tensor_test_norm)
    
    # Combine val + test for a rigorous CL evaluation or just use 'test'
    # Here we use standard 'test' split.
    full_test = BloodMNISTTensorTwice(root=root, split='test', download=True,
                                      tensor_train_aug=tensor_train_aug, 
                                      tensor_test_norm=tensor_test_norm)

    splits: List[TaskSplit] = []
    
    # BloodMNIST stores labels in .labels as (N, 1) numpy array
    train_targets = full_train.labels
    test_targets = full_test.labels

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