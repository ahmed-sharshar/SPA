from typing import Callable, Optional, Tuple
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinualModel(nn.Module):
    """
    Lightweight base class to match the API expected by ER-style continual
    learners. It wraps a backbone network and exposes helpers that all
    algorithms can share, including:

      * a common optimizer
      * an optional teacher snapshot for distillation
      * a per-task SPA-AT schedule helper
      * a simple replay-batch helper
    """

    def __init__(self, backbone: nn.Module, loss: nn.Module, args, transform: Optional[Callable] = None):
        super().__init__()
        self.net = backbone
        self.loss = loss
        self.args = args
        self.transform = transform

        # Device management
        device_str = getattr(args, 'device', 'auto')
        if device_str == 'auto':
            device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device_str)
        self.to(self.device)

        # Shared SGD optimizer
        self.opt = torch.optim.SGD(
            self.net.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

        # Optional teacher snapshot (for distillation)
        self.teacher: Optional[nn.Module] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    # ---------------------------------------------------------------------
    # Teacher snapshot & SPA-AT scheduling utilities
    # ---------------------------------------------------------------------
    def update_teacher(self) -> None:
        """
        Snapshot the current network as a frozen teacher for distillation.

        Only used when --spa_distill is enabled. When distillation is disabled
        we drop the teacher to avoid unnecessary memory usage.
        """
        if not getattr(self.args, 'spa_distill', False):
            self.teacher = None
            return

        self.teacher = copy.deepcopy(self.net).to(self.device)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def end_task(self, dataset=None) -> None:  # noqa: D401 - simple hook
        """
        Hook called at the end of each task.

        Algorithms overriding this method SHOULD call super().end_task(...),
        so that the teacher snapshot (used for robustness distillation) stays
        in sync with the latest model.
        """
        self.update_teacher()

    def spa_params_for_epoch(self, epoch_idx: Optional[int], is_replay: bool = False) -> Tuple[float, float]:
        """
        Per-task SPA-AT schedule.

        Given the epoch index *within the current task*, return:
            (step_size_phi, lambda_adv_target)

        * step_size_phi: spectral phase step size for SPA-AT
        * lambda_adv_target: mixing weight between adversarial and clean loss

        Schedule per task:
          - First `spa_warmup_epochs` epochs: no attack (0, 0)
          - Next `spa_rampup_epochs` epochs: linear ramp
          - Remaining epochs: full-strength attack
        """
        args = self.args
        if (epoch_idx is None) or (not getattr(args, 'use_spa_at', False)):
            return 0.0, 0.0

        warm = getattr(args, 'spa_warmup_epochs', 0)
        ramp = getattr(args, 'spa_rampup_epochs', 0)

        # Legacy single-lambda flag for backward compatibility
        base_lambda = getattr(args, 'spa_lambda_adv', 0.6)
        if is_replay:
            lambda_target = getattr(args, 'spa_lambda_adv_replay', None)
            if lambda_target is None:
                lambda_target = 0.5 * base_lambda
        else:
            lambda_target = getattr(args, 'spa_lambda_adv_current', None)
            if lambda_target is None:
                lambda_target = base_lambda

        step_target = getattr(args, 'spa_step_size', 0.0)

        # Warmup: no adversarial component
        if epoch_idx < warm:
            return 0.0, 0.0

        # Full-strength phase after warmup + ramp
        if epoch_idx >= warm + ramp:
            return step_target, lambda_target

        # Linear ramp between a gentle base and full strength
        progress = float(epoch_idx - warm) / max(1, ramp)
        base_step = 0.02
        base_lambda_start = 0.1

        step = base_step + progress * (step_target - base_step)
        lam = base_lambda_start + progress * (lambda_target - base_lambda_start)
        return step, lam

    def kd_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Standard KL-based distillation loss between teacher and student logits.
        """
        if teacher_logits is None:
            return torch.tensor(0.0, device=self.device)

        T = float(temperature)
        student_log_probs = F.log_softmax(student_logits / T, dim=1)
        with torch.no_grad():
            teacher_probs = F.softmax(teacher_logits / T, dim=1)

        loss = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')
        return loss * (T * T)

    # ---------------------------------------------------------------------
    # Simple replay helper (used by some algorithms)
    # ---------------------------------------------------------------------
    def _get_replay_batch(self, batch_size: int, include_logits: bool = False):
        if hasattr(self, 'buffer') and (self.buffer is not None) and (not self.buffer.is_empty()):
            bx, by, bna = self.buffer.get_data(batch_size, transform=self.transform)
            if include_logits:
                return bx, by, bna, None
            return bx, by, bna
        return None