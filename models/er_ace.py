import torch
from models.utils.continual_model import ContinualModel
from utils.args import ArgumentParser, add_management_args, add_experiment_args, add_rehearsal_args
from utils.buffer import Buffer
from spa_at import spa_at_attack

def get_parser() -> ArgumentParser:
    parser = ArgumentParser(description='Experience Replay with ACE masking (ER-ACE)')
    add_management_args(parser)
    add_experiment_args(parser)
    add_rehearsal_args(parser)
    return parser

class ErACE(ContinualModel):
    NAME = 'er_ace'
    COMPATIBILITY = ['class-il', 'task-il']

    def __init__(self, backbone, loss, args, transform):
        super().__init__(backbone, loss, args, transform)
        self.buffer = Buffer(self.args.buffer_size, self.device)
        self.seen_so_far = torch.tensor([], device=self.device, dtype=torch.long)
        self.num_classes = getattr(args, 'num_classes_total', None)
        if self.num_classes is None:
            raise ValueError('ErACE requires args.num_classes_total to be set.')
        self.task = 0

    def end_task(self, dataset=None):
        self.task += 1

    def _head_module(self):
        for name in ['fc', 'head', 'heads', 'classifier']:
            if hasattr(self.net, name):
                return getattr(self.net, name)
        return self.net

    def observe(self, inputs, labels, not_aug_inputs, current_task_labels,
                update_buffer: bool = True, buffer_examples=None, buffer_labels=None, **kwargs):
        device = self.device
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
        spa_steps_replay = getattr(self.args, 'spa_steps_replay', None)
        if spa_steps_replay is None:
            spa_steps_replay = spa_steps
        spa_eps_phi = getattr(self.args, 'spa_eps_phi', None)
        spa_eps_amp = getattr(self.args, 'spa_eps_amp', None)
        spa_mask_q = getattr(self.args, 'spa_mask_q', 0.9)
        spa_mask_type = getattr(self.args, 'spa_mask_type', 'soft')
        spa_topk_frac = getattr(self.args, 'spa_topk_frac', 0.2)
        clamp_min = getattr(self.args, 'spa_clamp_min', None)
        clamp_max = getattr(self.args, 'spa_clamp_max', None)
        spa_color_mode = getattr(self.args, 'spa_color_mode', 'rgb')
        spa_spectral_mode = getattr(self.args, 'spa_spectral_mode', 'phase')
        spa_step_size_amp_max = getattr(self.args, 'spa_step_size_amp', None)
        spa_phase_grad_mode = getattr(self.args, 'spa_phase_grad_mode', 'implicit')
        spa_naive_phase_eps = getattr(self.args, 'spa_naive_phase_eps', 1e-12)
        data_mean = getattr(self.args, 'data_mean', None)
        data_std = getattr(self.args, 'data_std', None)
        spa_debug = getattr(self.args, 'spa_debug', False)
        spa_debug_batches = getattr(self.args, 'spa_debug_batches_per_epoch', 1)
        spa_debug_steps = getattr(self.args, 'spa_debug_steps_per_attack', spa_steps)

        # Derive the current amplitude step size from the scheduled phase step size.
        # If spa_step_size_amp is not provided, we reuse the same step size.
        if spa_step_size_amp_max is None:
            adv_step_size_amp = adv_step_size
        else:
            phi_max = float(getattr(self.args, 'spa_step_size', 0.0))
            ratio = float(spa_step_size_amp_max) / phi_max if phi_max > 0.0 else 1.0
            adv_step_size_amp = float(adv_step_size) * ratio

        debug_this_batch = (
            use_spa and spa_debug and adv_batch_idx is not None
            and adv_batch_idx < spa_debug_batches
        )

        # Track seen classes
        present = labels.unique()
        self.seen_so_far = torch.cat([self.seen_so_far, present]).unique()

        # ------------------------------------------------------------------
        # 1) Clean forward with ACE masking
        # ------------------------------------------------------------------
        logits_clean = self.net(inputs)

        # ACE mask: unmask only classes present in current batch
        mask = torch.zeros_like(logits_clean, device=device)
        mask[:, present] = 1

        if self.task > 0:
            logits_clean = logits_clean.masked_fill(
                mask == 0, torch.finfo(logits_clean.dtype).min
            )

        loss_clean = self.loss(logits_clean, labels)

        # ------------------------------------------------------------------
        # 2) Optional SPA-AT adversarial branch (also ACE-masked)
        # ------------------------------------------------------------------
        do_adv = (
            use_spa
            and spa_steps > 0
            and adv_step_size > 0.0
            and adv_lambda_current > 0.0
        )

        if do_adv:
            adv_inputs = spa_at_attack(
                model=self.net,
                x=inputs.detach(),
                y=labels,
                criterion=self.loss,
                num_steps=spa_steps,
                step_size_phi=adv_step_size,
                eps_phi=spa_eps_phi,
                spectral_mode=spa_spectral_mode,
                step_size_amp=adv_step_size_amp,
                eps_amp=spa_eps_amp,
                phase_grad_mode=spa_phase_grad_mode,
                naive_phase_eps=spa_naive_phase_eps,
                mask_q=spa_mask_q,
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
                debug_tag=f"task={adv_task_id},epoch={adv_epoch},batch={adv_batch_idx}",
            )
            adv_inputs = adv_inputs.detach()

            logits_adv = self.net(adv_inputs)
            if self.task > 0:
                logits_adv = logits_adv.masked_fill(
                    mask == 0, torch.finfo(logits_adv.dtype).min
                )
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
                    linf = diff.abs().max(dim=1)[0].mean().item()

                    print(
                        f"[SPA-AT DEBUG][ER-ACE] task={adv_task_id}, epoch={adv_epoch}, batch={adv_batch_idx}: "
                        f"clean_acc={clean_acc:.2f}% | adv_acc={adv_acc:.2f}% | "
                        f"attack_drop={clean_acc - adv_acc:.2f}%"
                    )
                    print(
                        f"[SPA-AT DEBUG][ER-ACE] mean L2={l2:.4e}, mean L_inf={linf:.4e}"
                    )
        else:
            loss_main = loss_clean

        # ------------------------------------------------------------------
        # 3) Replay branch
        # ------------------------------------------------------------------
        loss_re = torch.tensor(0.0, device=device)
        replayed = 0

        if self.task > 0 and not self.buffer.is_empty():
            try:
                buf_inputs, buf_labels, _ = self.buffer.get_data(
                    self.args.minibatch_size, transform=self.transform
                )
            except Exception:
                buf_inputs, buf_labels = self.buffer.get_data(
                    self.args.minibatch_size, transform=self.transform
                )[:2]
            replayed = buf_inputs.size(0)

            # Clean replay loss (no ACE masking on replayed logits)
            logits_re_clean = self.net(buf_inputs)
            loss_re_clean = self.loss(logits_re_clean, buf_labels)
            loss_re = loss_re_clean

            # Optional SPA-AT adversarial branch on replay data
            do_adv_replay = (
                use_spa
                and spa_steps > 0
                and adv_step_size > 0.0
                and adv_lambda_replay > 0.0
            )
            if do_adv_replay:
                adv_buf_inputs = spa_at_attack(
                    model=self.net,
                    x=buf_inputs.detach(),
                    y=buf_labels,
                    criterion=self.loss,
                    num_steps=spa_steps_replay,
                    step_size_phi=adv_step_size,
                    eps_phi=spa_eps_phi,
                    spectral_mode=spa_spectral_mode,
                    step_size_amp=adv_step_size_amp,
                    eps_amp=spa_eps_amp,
                    phase_grad_mode=spa_phase_grad_mode,
                    naive_phase_eps=spa_naive_phase_eps,
                    mask_q=spa_mask_q,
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
                loss_re_adv = self.loss(logits_re_adv, buf_labels)
                loss_re = adv_lambda_replay * loss_re_adv + (1.0 - adv_lambda_replay) * loss_re_clean

        # Original ER-ACE: sum clean (now main) and replay losses
        loss = loss_main + loss_re

        # ------------------------------------------------------------------
        # 4) Optimizer step
        # ------------------------------------------------------------------
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        # ------------------------------------------------------------------
        # 5) Buffer write (unchanged)
        # ------------------------------------------------------------------
        if update_buffer:
            if buffer_examples is not None and buffer_labels is not None:
                ex = buffer_examples
                lb = buffer_labels
            else:
                ex = not_aug_inputs
                lb = labels
                if current_task_labels != []:
                    mask_list = torch.stack([lb == l for l in current_task_labels])
                    sel = torch.any(mask_list, dim=0)
                    ex = ex[sel]
                    lb = lb[sel]
            if isinstance(ex, torch.Tensor) and ex.nelement() != 0:
                self.buffer.add_data(examples=ex, labels=lb)

        # ------------------------------------------------------------------
        # 6) Debug
        # ------------------------------------------------------------------
        if debug and self.task > 0:
            masked_count = (mask == 0).sum(dim=1).float().mean().item()
            print(f"[DBG][ACE] task={self.task} avg_masked_per_sample={masked_count:.1f}")
            if replayed > 0:
                print(f"[DBG][ACE] replay_on: current={inputs.size(0)} total={inputs.size(0)+replayed}")

        return float(loss.item())