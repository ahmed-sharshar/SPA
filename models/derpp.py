import random
from typing import Optional

import torch
import torch.nn.functional as F

from models.utils.continual_model import ContinualModel
from utils.args import ArgumentParser, add_management_args, add_experiment_args, add_rehearsal_args
from spa_at import spa_at_attack


def get_parser() -> ArgumentParser:
    """
    Optional algorithm-specific parser (not used by main.py, which builds a
    global parser). Kept for compatibility with Mammoth-style API.
    """
    parser = ArgumentParser(description='Dark Experience Replay++ (DER++)')
    add_management_args(parser)
    add_experiment_args(parser)
    add_rehearsal_args(parser)
    return parser


class DerppBuffer:
    """
    Reservoir buffer for DER++ that stores NOT-AUGMENTED images in [0,1],
    their labels, and the corresponding logits produced by the model at
    insertion time.

    Sampling applies a tensor-level transform and optionally returns logits.
    """

    def __init__(self, buffer_size: int, device: torch.device):
        self.buffer_size = int(buffer_size)
        self.device = device
        self.examples: Optional[torch.Tensor] = None  # (N, 3, H, W), float32 in [0,1], CPU
        self.labels: Optional[torch.Tensor] = None    # (N,), CPU
        self.logits: Optional[torch.Tensor] = None    # (N, C), CPU
        self.n_seen: int = 0

    def is_empty(self) -> bool:
        return self.examples is None or self.examples.size(0) == 0

    @torch.no_grad()
    def add_data(
        self,
        examples: torch.Tensor,
        labels: torch.Tensor,
        logits: torch.Tensor,
    ) -> None:
        """
        Reservoir sampling. All tensors are detached and moved to CPU.

        `examples` must be NOT-AUGMENTED images in [0,1] (same convention as
        the main Buffer used by ER / ER-ACE).
        """
        ex = examples.detach().to('cpu')
        lb = labels.detach().to('cpu')
        lg = logits.detach().to('cpu')

        if ex.size(0) != lb.size(0) or ex.size(0) != lg.size(0):
            raise ValueError(
                "examples, labels, and logits must have the same batch size "
                f"(got {ex.size(0)}, {lb.size(0)}, {lg.size(0)})"
            )

        n_new = ex.size(0)

        # First allocation
        if self.examples is None:
            take = min(self.buffer_size, n_new)
            self.examples = ex[:take].clone()
            self.labels = lb[:take].clone()
            self.logits = lg[:take].clone()
            self.n_seen = take
            start_idx = take
        else:
            start_idx = 0

        # Reservoir over the remaining items
        for i in range(start_idx, n_new):
            self.n_seen += 1
            if self.examples.size(0) < self.buffer_size:
                # Append until buffer is full
                self.examples = torch.cat([self.examples, ex[i:i + 1]], dim=0)
                self.labels = torch.cat([self.labels, lb[i:i + 1]], dim=0)
                self.logits = torch.cat([self.logits, lg[i:i + 1]], dim=0)
            else:
                # Standard reservoir replacement
                j = random.randint(0, self.n_seen - 1)
                if j < self.buffer_size:
                    self.examples[j] = ex[i]
                    self.labels[j] = lb[i]
                    self.logits[j] = lg[i]

    def get_data(
        self,
        size: int,
        transform=None,
        return_logits: bool = False,
    ):
        """
        Sample a mini-batch from the buffer.

        Args:
            size: desired buffer batch size.
            transform: tensor-level transform (e.g., train-time augmentation
                + normalization). If None, the raw [0,1] examples are returned.
            return_logits: if True, also returns the stored logits.

        Returns:
            If return_logits is False:
                (augmented_inputs, labels, not_aug_inputs)
            If return_logits is True:
                (augmented_inputs, labels, not_aug_inputs, logits)
        """
        if self.is_empty():
            raise RuntimeError("Cannot sample from an empty DER++ buffer.")

        n = self.examples.size(0)
        size = min(size, n)
        idx = torch.randint(0, n, (size,))

        not_aug = self.examples[idx]  # CPU [0,1]
        labels = self.labels[idx]
        logits = self.logits[idx]

        if transform is None:
            x = not_aug.clone()
        else:
            # Apply transform per-sample; transform must accept tensors
            x_list = [transform(sample) for sample in not_aug]
            x = torch.stack(x_list, dim=0)

        x = x.to(self.device)
        labels = labels.to(self.device)
        not_aug = not_aug.to(self.device)
        logits = logits.to(self.device)

        if return_logits:
            return x, labels, not_aug, logits
        else:
            return x, labels, not_aug


class Derpp(ContinualModel):
    """Continual learning via Dark Experience Replay++ (DER++)."""
    NAME = 'derpp'
    COMPATIBILITY = ['class-il', 'task-il']

    def __init__(self, backbone, loss, args, transform):
        super().__init__(backbone, loss, args, transform)
        # Dedicated buffer that also stores logits
        self.buffer = DerppBuffer(self.args.buffer_size, self.device)

    def observe(
        self,
        inputs,
        labels,
        not_aug_inputs,
        current_task_labels=None,
        update_buffer: bool = True,
        buffer_examples=None,
        buffer_labels=None,
        **kwargs,
    ):
        """
        Training step for DER++ with optional SPA-AT adversarial training.

        The signature matches the one expected by `train.continual_train`.

        SPA-AT interaction:
          * Current batch: optional SPA-AT on normalized inputs, mixed with
            clean loss using `adv_lambda_current`.
          * Replay:
              - MSE distillation term uses CLEAN replay inputs only.
              - CE replay term can optionally be adversarially trained using
                `adv_lambda_replay`.

        Buffer policy (`buffer_examples` / `buffer_labels`) is
        currently ignored: DER++ always stores the provided `not_aug_inputs`
        and corresponding logits, as in the original formulation.
        """
        del current_task_labels, buffer_examples, buffer_labels  # not used in DER++

        debug = getattr(self.args, 'debug', False)

        # --- SPA-AT configuration from kwargs / args ---
        adv_step_size = float(kwargs.get('adv_step_size', 0.0))

        # Support separate adversarial mixing weights for current vs replay batches.
        # If only `adv_lambda` is provided (legacy), use it for both.
        if ('adv_lambda_current' in kwargs) or ('adv_lambda_replay' in kwargs):
            adv_lambda_current = float(kwargs.get('adv_lambda_current', 0.0))
            adv_lambda_replay = float(kwargs.get('adv_lambda_replay', 0.0))
        else:
            adv_lambda_current = float(kwargs.get('adv_lambda', 0.0))
            adv_lambda_replay = adv_lambda_current

        adv_epoch = kwargs.get('adv_epoch', None)
        adv_task_id = kwargs.get('adv_task_id', None)
        adv_batch_idx = kwargs.get('adv_batch_idx', None)

        use_spa = getattr(self.args, 'use_spa_at', False)
        spa_steps = getattr(self.args, 'spa_steps', 0)
        spa_mask_type = getattr(self.args, 'spa_mask_type', 'soft')
        spa_topk_frac = getattr(self.args, 'spa_topk_frac', 0.2)
        clamp_min = getattr(self.args, 'spa_clamp_min', None)
        clamp_max = getattr(self.args, 'spa_clamp_max', None)
        spa_color_mode = getattr(self.args, 'spa_color_mode', 'rgb')
        data_mean = getattr(self.args, 'data_mean', None)
        data_std = getattr(self.args, 'data_std', None)
        spa_debug = getattr(self.args, 'spa_debug', False)
        spa_debug_batches = getattr(self.args, 'spa_debug_batches_per_epoch', 1)
        spa_debug_steps = getattr(self.args, 'spa_debug_steps_per_attack', spa_steps)

        debug_this_batch = (
            use_spa and spa_debug and adv_batch_idx is not None
            and adv_batch_idx < spa_debug_batches
        )

        # ------------------------------------------------------------------
        # 1) Clean forward on current batch
        # ------------------------------------------------------------------
        logits_clean = self.net(inputs)
        loss_clean = self.loss(logits_clean, labels)

        # ------------------------------------------------------------------
        # 2) Optional SPA-AT adversarial branch on CURRENT data
        # ------------------------------------------------------------------
        do_adv_current = (
            use_spa
            and spa_steps > 0
            and adv_step_size > 0.0
            and adv_lambda_current > 0.0
        )

        if do_adv_current:
            # Generate adversarial examples in normalized space
            adv_inputs = spa_at_attack(
                model=self.net,
                x=inputs.detach(),
                y=labels,
                criterion=self.loss,
                num_steps=spa_steps,
                step_size_phi=adv_step_size,
                mask_type=spa_mask_type,
                topk_frac=spa_topk_frac,
                clamp_min=clamp_min,
                clamp_max=clamp_max,
                color_mode=spa_color_mode,
                data_mean=data_mean,
                data_std=data_std,
                random_init_phase=False,
                debug=debug_this_batch,
                debug_steps=min(spa_debug_steps, spa_steps),
                debug_tag=f"[current] task={adv_task_id},epoch={adv_epoch}",
            )
            adv_inputs = adv_inputs.detach()
            logits_adv = self.net(adv_inputs)
            loss_adv = self.loss(logits_adv, labels)
            loss_main = adv_lambda_current * loss_adv + (1.0 - adv_lambda_current) * loss_clean

            if debug and debug_this_batch:
                with torch.no_grad():
                    _, clean_pred = logits_clean.max(1)
                    _, adv_pred = logits_adv.max(1)
                    clean_acc = 100.0 * clean_pred.eq(labels).sum().item() / labels.size(0)
                    adv_acc = 100.0 * adv_pred.eq(labels).sum().item() / labels.size(0)

                    diff = (adv_inputs - inputs).view(inputs.size(0), -1)
                    l2 = diff.norm(p=2, dim=1).mean().item()
                    linf = diff.abs().max(1)[0].mean().item()

                    print(f"[DBG][DERPP][CURRENT] task={adv_task_id},epoch={adv_epoch},batch={adv_batch_idx} "
                          f"clean_acc={clean_acc:.2f} adv_acc={adv_acc:.2f} L2={l2:.4f} L_inf={linf:.4f}")
        else:
            loss_main = loss_clean

        # ------------------------------------------------------------------
        # 3) DER++ buffer-based losses (distillation + replay CE)
        # ------------------------------------------------------------------
        loss_mse = 0.0
        loss_replay_ce = 0.0

        if not self.buffer.is_empty():
            # 3a) MSE distillation term on CLEAN replay inputs
            buf_inputs_mse, _, _, buf_logits = self.buffer.get_data(
                self.args.minibatch_size,
                transform=self.transform,
                return_logits=True,
            )
            buf_outputs_mse = self.net(buf_inputs_mse)
            loss_mse = self.args.alpha * F.mse_loss(buf_outputs_mse, buf_logits)

            # 3b) CE replay term with optional SPA-AT on replayed inputs
            buf_inputs_ce, buf_labels_ce, _ = self.buffer.get_data(
                self.args.minibatch_size,
                transform=self.transform,
                return_logits=False,
            )
            logits_re_clean = self.net(buf_inputs_ce)
            loss_ce_clean = self.args.beta * self.loss(logits_re_clean, buf_labels_ce)

            do_adv_replay = (
                use_spa
                and spa_steps > 0
                and adv_step_size > 0.0
                and adv_lambda_replay > 0.0
            )

            if do_adv_replay:
                adv_buf_inputs = spa_at_attack(
                    model=self.net,
                    x=buf_inputs_ce.detach(),
                    y=buf_labels_ce,
                    criterion=self.loss,
                    num_steps=spa_steps,
                    step_size_phi=adv_step_size,
                    mask_type=spa_mask_type,
                    topk_frac=spa_topk_frac,
                    clamp_min=clamp_min,
                    clamp_max=clamp_max,
                    color_mode=spa_color_mode,
                    data_mean=data_mean,
                    data_std=data_std,
                    random_init_phase=False,
                    debug=False,
                    debug_steps=min(spa_debug_steps, spa_steps),
                    debug_tag=f"[replay] task={adv_task_id},epoch={adv_epoch}",
                )
                adv_buf_inputs = adv_buf_inputs.detach()
                logits_re_adv = self.net(adv_buf_inputs)
                loss_ce_adv = self.args.beta * self.loss(logits_re_adv, buf_labels_ce)
                loss_replay_ce = adv_lambda_replay * loss_ce_adv + (1.0 - adv_lambda_replay) * loss_ce_clean
            else:
                loss_replay_ce = loss_ce_clean

        # ------------------------------------------------------------------
        # 4) Combine losses and backprop
        # ------------------------------------------------------------------
        loss = loss_main + loss_mse + loss_replay_ce

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        # ------------------------------------------------------------------
        # 5) Buffer write (DER++ style)
        # ------------------------------------------------------------------
        if update_buffer:
            # `not_aug_inputs` should already be in [0,1], but clamp defensively
            ex = not_aug_inputs.detach().clamp(0.0, 1.0)
            lb = labels.detach()
            # Store logits for CLEAN current inputs (before SPA attack)
            lg = logits_clean.detach()
            self.buffer.add_data(examples=ex, labels=lb, logits=lg)

        return float(loss.item())