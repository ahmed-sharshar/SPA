from typing import Optional, Tuple
import random
import torch

class Buffer:
    """
    Simple reservoir buffer that stores NOT-AUGMENTED images as tensors in [0,1].
    On sampling, it applies the provided `transform` (which must accept tensors).
    """
    def __init__(self, buffer_size: int, device: torch.device):
        self.buffer_size = int(buffer_size)
        self.device = device
        self.examples: Optional[torch.Tensor] = None  # (N, 3, H, W), float32 in [0,1]
        self.labels: Optional[torch.Tensor] = None    # (N,)
        self.n_seen = 0

    def is_empty(self) -> bool:
        return (self.examples is None) or (self.examples.size(0) == 0)

    @torch.no_grad()
    def add_data(self, examples: torch.Tensor, labels: torch.Tensor):
        """
        Reservoir sampling. `examples` are NOT-AUGMENTED tensors in [0,1].
        """
        ex = examples.detach().to('cpu')
        lb = labels.detach().to('cpu')
        n_new = ex.size(0)

        if self.examples is None:
            take = min(self.buffer_size, n_new)
            self.examples = ex[:take].clone()
            self.labels = lb[:take].clone()
            self.n_seen = take
            # If still have remaining, continue reservoir below
            start_idx = take
        else:
            start_idx = 0

        # Reservoir over the rest (or all if buffer was already allocated)
        for i in range(start_idx, n_new):
            self.n_seen += 1
            if self.examples.size(0) < self.buffer_size:
                # append
                self.examples = torch.cat([self.examples, ex[i:i+1]], dim=0)
                self.labels = torch.cat([self.labels, lb[i:i+1]], dim=0)
            else:
                j = random.randint(0, self.n_seen - 1)
                if j < self.buffer_size:
                    self.examples[j] = ex[i]
                    self.labels[j] = lb[i]

    def get_data(self, size: int, transform=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (augmented_examples, labels, not_aug_examples). Augmentation is performed per-sample by `transform`.
        """
        assert not self.is_empty()
        n = self.examples.size(0)
        size = min(size, n)
        idx = torch.randint(0, n, (size,))

        not_aug = self.examples[idx]  # CPU [0,1]
        labels = self.labels[idx]

        if transform is None:
            x = not_aug.clone()
        else:
            # Apply transform per-sample; transform must accept tensors
            x_list = [transform(sample) for sample in not_aug]
            x = torch.stack(x_list, dim=0)

        # Move to device for training
        return x.to(self.device), labels.to(self.device), not_aug.to(self.device)
