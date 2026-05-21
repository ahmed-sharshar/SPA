import os
import random  # <--- ADDED
from dataclasses import dataclass
from typing import List, Optional
import torch
from torch.utils.data import Subset, DataLoader, Dataset
import torchvision.transforms as T
import numpy as np

try:
    from wilds import get_dataset
except ImportError:
    raise ImportError("Please install wilds: pip install wilds")

# Camelyon17 has 5 hospitals (centers 0, 1, 2, 3, 4).
TASKS = [0, 1, 2, 3, 4]

CAMELYON_MEAN = (0.485, 0.456, 0.406)
CAMELYON_STD  = (0.229, 0.224, 0.225)

# --- CONFIGURATION ---
SAMPLE_PERCENTAGE = 0.20  # 20% of the available data per hospital
TRAIN_RATIO = 0.8         # Of that 20%, 80% goes to Train, 20% to Test

# CHANGE THIS TO RESIZE: Set to 32 for CIFAR compatibility, or None for original 96x96
RESIZE_TO = 64 

# --- REPRODUCIBILITY HELPER ---
def seed_worker(worker_id):
    """
    Ensures that each data loader worker has a deterministic seed 
    derived from the main process seed.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class CamelyonWrapper(Dataset):
    """
    Wraps a WILDS subset to match the project's interface:
    - Train: returns (x_aug, x_plain, y, idx)
    - Test:  returns (x_norm, y)
    - Resizes to `resize_to` if provided, else keeps original 96x96.
    """
    def __init__(self, wilds_subset, train, tensor_train_aug, tensor_test_norm, resize_to=None):
        self.ds = wilds_subset
        self.train_mode = train
        self.tensor_train_aug = tensor_train_aug
        self.tensor_test_norm = tensor_test_norm
        
        transforms_list = []
        if resize_to is not None:
            transforms_list.append(T.Resize((resize_to, resize_to)))
        transforms_list.append(T.ToTensor())

        self._to_tensor = T.Compose(transforms_list)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        # WILDS __getitem__ returns (x, y, metadata)
        img, y, metadata = self.ds[idx]
        
        # img is PIL Image -> (Resize) -> Tensor [0,1]
        x_plain = self._to_tensor(img)
        
        # y is Tensor usually, convert to int
        if torch.is_tensor(y):
            y = int(y.item())
            
        if self.train_mode:
            # Augment for training
            x_aug = self.tensor_train_aug(x_plain)
            return x_aug, x_plain, y, idx
        else:
            # Normalize for testing
            x = self.tensor_test_norm(x_plain)
            return x, y

@dataclass
class TaskSplit:
    task_id: int
    classes: List[int] # Binary: 0 (Normal), 1 (Tumor)
    train_loader: DataLoader
    test_loader: DataLoader

def _build_tensor_transforms(image_size):
    # Dynamic padding: usually 1/8th of image size (4 for 32px, 12 for 96px)
    padding = image_size // 8
    
    tensor_train_aug = T.Compose([
        T.RandomCrop(image_size, padding=padding), 
        T.RandomHorizontalFlip(),
        T.Normalize(CAMELYON_MEAN, CAMELYON_STD),
    ])
    tensor_test_norm = T.Compose([
        T.Normalize(CAMELYON_MEAN, CAMELYON_STD),
    ])
    return tensor_train_aug, tensor_test_norm

def build_splits_and_transforms(root: str, num_workers: int, batch_size: int):
    """
    Loads Camelyon17, groups by Hospital, samples percentage of images per hospital,
    and returns TaskSplits.
    """
    print(f"Loading Camelyon17 from {root}...")
    
    # Fix path if user points to inner folder
    if root.endswith("camelyon17_v1.0"):
        root = os.path.dirname(root)

    # Load Full Dataset
    full_dataset = get_dataset(dataset="camelyon17", root_dir=root, download=False)
    
    # Determine working size (default 96 if RESIZE_TO is None)
    current_size = RESIZE_TO if RESIZE_TO is not None else 96
    print(f"Camelyon17 Image Mode: {'Resizing to ' + str(current_size) if RESIZE_TO else 'Original 96x96'}")

    tensor_train_aug, tensor_test_norm = _build_tensor_transforms(current_size)
    splits: List[TaskSplit] = []

    # Get hospital column from metadata (Column 0 = hospital)
    metadata = full_dataset.metadata_array
    hospital_ids = metadata[:, 0]

    # --- REPRODUCIBILITY: GENERATOR ---
    # Create a generator that uses the current global seed (set in main.py)
    # This ensures the shuffle in DataLoader is the same every time.
    g = torch.Generator()
    g.manual_seed(torch.initial_seed()) # <--- ADDED

    for t, hospital_id in enumerate(TASKS):
        hospital_id = int(hospital_id)
        
        # 1. Find all indices for this hospital
        all_indices_for_hospital = torch.where(hospital_ids == hospital_id)[0].numpy()
        total_available = len(all_indices_for_hospital)
        
        # 2. Calculate limit dynamically 
        limit = int(total_available * SAMPLE_PERCENTAGE)
        
        # 3. Randomly select that percentage
        # Uses a fixed seed (42+t) here to ensure the subset selection is always the same
        # regardless of the global seed (optional, but good for data consistency)
        rng = np.random.default_rng(seed=42 + t)
        selected_indices = rng.choice(all_indices_for_hospital, size=limit, replace=False)
        
        # 4. Split into Train/Test
        split_point = int(limit * TRAIN_RATIO)
        train_indices = selected_indices[:split_point]
        test_indices = selected_indices[split_point:]
        
        # 5. Create Subsets
        train_subset = Subset(full_dataset, train_indices)
        test_subset = Subset(full_dataset, test_indices)
        
        # 6. Wrap with Transforms (Pass resize option)
        train_ds = CamelyonWrapper(train_subset, train=True, 
                                   tensor_train_aug=tensor_train_aug, 
                                   tensor_test_norm=tensor_test_norm,
                                   resize_to=RESIZE_TO)
        
        test_ds = CamelyonWrapper(test_subset, train=False, 
                                  tensor_train_aug=tensor_train_aug, 
                                  tensor_test_norm=tensor_test_norm,
                                  resize_to=RESIZE_TO)

        # 7. Create DataLoaders with SEEDING
        tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True, drop_last=True,
                               worker_init_fn=seed_worker, generator=g) # <--- ADDED
        
        te_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, pin_memory=True,
                               worker_init_fn=seed_worker, generator=g) # <--- ADDED

        splits.append(TaskSplit(task_id=t, classes=[0, 1], train_loader=tr_loader, test_loader=te_loader))
        
        print(f"Task {t} (Hospital {hospital_id}): Total {total_available} -> Took {int(SAMPLE_PERCENTAGE*100)}% ({limit}) -> "
              f"Train: {len(train_ds)}, Test: {len(test_ds)}")

    return splits, tensor_train_aug, tensor_test_norm