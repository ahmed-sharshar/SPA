from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Callable, Tuple
import time
import torch
from tqdm import tqdm
from utils.metrics import (
    evaluate_accuracy,
    compute_cl_metrics,
    evaluate_under_spa_attack,
    evaluate_under_spa_attack_across_seen,
)
from spa_at import spa_scheduler


@dataclass
class TaskSplit:
    task_id: int
    classes: list
    train_loader: torch.utils.data.DataLoader
    test_loader: torch.utils.data.DataLoader


def continual_train(
    model,
    task_splits: List[TaskSplit],
    tensor_test_norm,
    epochs: int = 5,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Trains across tasks, builds the evaluation matrix R, and returns metrics.

    Modes:
      * Baseline (use_spa_at == False):
          - Training identical to original ER/ER-ACE/DER++ baseline.
          - No per-epoch evaluation or robust eval.
          - Only per-task evaluation (R matrix).

      * SPA-AT training (use_spa_at == True):
          - Uses the SPA-AT curriculum schedule.
          - Optional robust eval controlled by spa_robust_eval / spa_robust_eval_every.

      * SPA evaluation-only (spa_eval == True):
          - After each task, run SPA attack for evaluation ONLY (no training),
            across all seen tasks, using spa_steps, spa_step_size, spa_mask_type, etc.
          - Works with both baseline and SPA-AT training.
    """
    device = device or getattr(model, 'device', ('cuda' if torch.cuda.is_available() else 'cpu'))
    model.device = device
    T = len(task_splits)
    debug = getattr(getattr(model, 'args', None), 'debug', False)

    args = getattr(model, 'args', None)

    # Global SPA-related flags
    use_spa_training = bool(getattr(args, 'use_spa_at', False)) if args is not None else False
    spa_eval_flag = bool(getattr(args, 'spa_eval', False)) if args is not None else False
    robust_eval_flag = bool(getattr(args, 'spa_robust_eval', False)) if args is not None else False

    # SPA attack hyperparameters used for *evaluation* (robust_eval and spa_eval)
    if args is not None:
        spa_steps_eval = getattr(args, 'spa_steps', 0)
        spa_step_size_eval = getattr(args, 'spa_step_size', 0.0)
        spa_mask_type_eval = getattr(args, 'spa_mask_type', 'soft')
        spa_topk_frac_eval = getattr(args, 'spa_topk_frac', 0.2)
        spa_clamp_min_eval = getattr(args, 'spa_clamp_min', None)
        spa_clamp_max_eval = getattr(args, 'spa_clamp_max', None)
    else:
        spa_steps_eval = 0
        spa_step_size_eval = 0.0
        spa_mask_type_eval = 'soft'
        spa_topk_frac_eval = 0.2
        spa_clamp_min_eval = None
        spa_clamp_max_eval = None

    # Evaluation matrix R
    R = torch.full((T + 1, T), float('nan'))

    # Row 0: baseline before any training
    model.eval()
    with torch.no_grad():
        for j, ts in enumerate(task_splits):
            R[0, j] = evaluate_accuracy(model, ts.test_loader, device)
    if debug:
        print("[DBG][METRICS] Row 0 (baseline) =", [f"{float(x):.2f}" for x in R[0, :]])

    acc_after_each_task: List[float] = []
    robust_acc_after_each_task: List[float] = []
    spa_eval_acc_after_each_task: List[float] = []

    use_cuda = hasattr(model, 'device') and str(model.device).startswith('cuda')

    def _sync():
        if use_cuda:
            torch.cuda.synchronize()

    for t, ts in enumerate(task_splits):
        # Pre-task eval on about-to-be-learned task j=t
        model.eval()
        with torch.no_grad():
            R[t, t] = evaluate_accuracy(model, ts.test_loader, device)
        if debug:
            print(f"[DBG][METRICS] Pre-task eval R[{t},{t}] (task {t+1}) = {float(R[t, t]):.2f}%")

        # ---- Train ----
        for ep in range(epochs):
            # Optional SPA-AT curriculum (PER-TASK schedule: epoch index is within this task)
            use_spa = use_spa_training
            if use_spa:
                epoch_in_task = ep
                base_lambda = getattr(model.args, 'spa_lambda_adv', 0.0)

                # Max adversarial weight for current-task batches
                lambda_adv_cur_max = getattr(model.args, 'spa_lambda_adv_current', None)
                if lambda_adv_cur_max is None:
                    lambda_adv_cur_max = base_lambda

                # Max adversarial weight for replay batches (default: half strength)
                lambda_adv_re_max = getattr(model.args, 'spa_lambda_adv_replay', None)
                if lambda_adv_re_max is None:
                    lambda_adv_re_max = 0.5 * base_lambda

                # Schedule for current-task data
                cur_step, cur_lambda_cur = spa_scheduler(
                    epoch=epoch_in_task,
                    warmup_epochs=model.args.spa_warmup_epochs,
                    rampup_epochs=model.args.spa_rampup_epochs,
                    step_size_max=model.args.spa_step_size,
                    lambda_adv_max=lambda_adv_cur_max,
                )
                # Schedule for replay data (shares the same step size, different lambda target)
                _, cur_lambda_re = spa_scheduler(
                    epoch=epoch_in_task,
                    warmup_epochs=model.args.spa_warmup_epochs,
                    rampup_epochs=model.args.spa_rampup_epochs,
                    step_size_max=model.args.spa_step_size,
                    lambda_adv_max=lambda_adv_re_max,
                )
            else:
                cur_step, cur_lambda_cur, cur_lambda_re = 0.0, 0.0, 0.0

            model.train()
            pbar = tqdm(ts.train_loader, desc=f"Task {t+1} / Epoch {ep+1}")
            for step_idx, batch in enumerate(pbar):
                # Support (x_aug, x_plain, y, idx) | (x_aug, x_plain, y) | (x, y)
                idx = None
                if isinstance(batch, (list, tuple)) and len(batch) == 4:
                    x_loader, x_plain, y, idx = batch
                elif isinstance(batch, (list, tuple)) and len(batch) == 3:
                    x_loader, x_plain, y = batch
                elif isinstance(batch, (list, tuple)) and len(batch) == 2:
                    x_loader, y = batch
                    x_plain = x_loader.clone()  # best effort fallback
                else:
                    raise RuntimeError("Unexpected batch structure.")

                x = x_loader
                y_use = y
                x_plain_use = x_plain

                # Move to device
                x = x.to(device, non_blocking=True)
                x_plain_use = x_plain_use.to(device, non_blocking=True)
                y_use = y_use.to(device, non_blocking=True)

                _sync(); t0 = time.perf_counter()
                loss_val = model.observe(
                    x, y_use,
                    not_aug_inputs=x_plain_use,
                    current_task_labels=ts.classes,
                    update_buffer=True,
                    adv_step_size=cur_step,
                    adv_lambda_current=cur_lambda_cur,
                    adv_lambda_replay=cur_lambda_re,
                    adv_epoch=ep,
                    adv_task_id=t,
                    adv_batch_idx=step_idx
                )
                _sync(); t1 = time.perf_counter()
                step_ms = (t1 - t0) * 1000.0
                if debug:
                    pbar.set_postfix(loss=f"{loss_val:.4f}", step_ms=f"{step_ms:.2f}")

            # ---- Per-epoch validation on the current task ----
            # NOTE: This is ONLY for SPA-AT training. For baseline (use_spa_at == False),
            # we skip per-epoch evaluation to match the original baseline behaviour.
            if use_spa_training:
                model.eval()
                with torch.no_grad():
                    acc_epoch = evaluate_accuracy(model, ts.test_loader, device)
                print(f"Task {t+1} / Epoch {ep+1}: val acc (current task) = {acc_epoch:.2f}%")

                # Optional per-epoch robust evaluation on the current task
                if robust_eval_flag:
                    adv_acc_epoch = evaluate_under_spa_attack(
                        model=model,
                        loader=ts.test_loader,
                        criterion=model.loss,
                        spa_steps=spa_steps_eval,
                        spa_step_size=spa_step_size_eval,
                        spa_mask_type=spa_mask_type_eval,
                        spa_topk_frac=spa_topk_frac_eval,
                        clamp_min=spa_clamp_min_eval,
                        clamp_max=spa_clamp_max_eval,
                        device=device,
                    )
                    print(f"Task {t+1} / Epoch {ep+1}: robust acc (current task, SPA-AT) = {adv_acc_epoch:.2f}%")

                model.train()

        # ---- After-task evaluation on all seen tasks ----
        model.eval()
        with torch.no_grad():
            seen_accs = []
            for j_seen in range(t + 1):
                acc_j = evaluate_accuracy(model, task_splits[j_seen].test_loader, device)
                R[t + 1, j_seen] = acc_j
                seen_accs.append(acc_j)
            acc_mean_seen = float(sum(seen_accs) / len(seen_accs))
        acc_after_each_task.append(acc_mean_seen)
        print(f"*** Test accuracy after task {t+1}: {acc_mean_seen:.2f}%")

        # Optional SPA-AT robust evaluation on seen tasks (only when training with SPA-AT)
        if robust_eval_flag and use_spa_training:
            every = max(1, getattr(model.args, 'spa_robust_eval_every', 1))
            if ((t + 1) % every) == 0:
                loaders_seen = [ts2.test_loader for ts2 in task_splits[:t+1]]
                adv_acc = evaluate_under_spa_attack_across_seen(
                    model=model,
                    seen_test_loaders=loaders_seen,
                    criterion=model.loss,
                    spa_steps=spa_steps_eval,
                    spa_step_size=spa_step_size_eval,
                    spa_mask_type=spa_mask_type_eval,
                    spa_topk_frac=spa_topk_frac_eval,
                    clamp_min=spa_clamp_min_eval,
                    clamp_max=spa_clamp_max_eval,
                    device=device,
                )
                robust_acc_after_each_task.append(adv_acc)
                print(f"*** Robust SPA-AT accuracy after task {t+1}: {adv_acc:.2f}%")

        # SPA evaluation-only mode (no training effect) – can be used with baseline
        if spa_eval_flag:
            loaders_seen = [ts2.test_loader for ts2 in task_splits[:t+1]]
            spa_acc = evaluate_under_spa_attack_across_seen(
                model=model,
                seen_test_loaders=loaders_seen,
                criterion=model.loss,
                spa_steps=spa_steps_eval,
                spa_step_size=spa_step_size_eval,
                spa_mask_type=spa_mask_type_eval,
                spa_topk_frac=spa_topk_frac_eval,
                clamp_min=spa_clamp_min_eval,
                clamp_max=spa_clamp_max_eval,
                device=device,
            )
            spa_eval_acc_after_each_task.append(spa_acc)
            print(f"*** SPA eval accuracy after task {t+1}: {spa_acc:.2f}%")

        if hasattr(model, 'end_task'):
            try:
                model.end_task(task_splits[t].train_loader.dataset)
            except TypeError:
                model.end_task()

    # ---- Final CL metrics ----
    metrics = compute_cl_metrics(R)
    if debug:
        print("[DBG][METRICS] Final R-matrix:")
        for i in range(T + 1):
            row = [f"{float(x):.2f}" for x in R[i, :]]
            print(f"[DBG][METRICS] R[{i}, :] = {row}")

    out = {
        "acc_after_each_task": acc_after_each_task,
        "R": R,
        "metrics": metrics
    }
    if len(robust_acc_after_each_task) > 0:
        out["robust_acc_after_each_task"] = robust_acc_after_each_task
    if len(spa_eval_acc_after_each_task) > 0:
        out["spa_eval_acc_after_each_task"] = spa_eval_acc_after_each_task
    return out