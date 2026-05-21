import torch
import torch.nn as nn

import random
import numpy as np
import os


from utils.args import (ArgumentParser, add_management_args, add_experiment_args,
                        add_rehearsal_args, add_selection_args,
                        add_adv_args)
from train import continual_train

def build_parser():
    parser = ArgumentParser(description='Continual learning driver')
    add_management_args(parser)
    add_experiment_args(parser)
    add_rehearsal_args(parser)
    add_selection_args(parser)
    add_adv_args(parser)
    return parser

def build_dataset_and_transforms(args):
    if args.dataset == 'split_cifar10':
        from data.split_cifar10 import build_splits_and_transforms, CIFAR_MEAN, CIFAR_STD
        splits, tensor_train_aug, tensor_test_norm = build_splits_and_transforms(
            root=args.dataset_root, num_workers=args.num_workers, batch_size=args.batch_size
        )
        # expose stats for SPA-AT evaluation in YCbCr mode
        args.data_mean = CIFAR_MEAN
        args.data_std = CIFAR_STD
    elif args.dataset == 'split_cifar100':
        from data.split_cifar100 import build_splits_and_transforms, CIFAR_MEAN, CIFAR_STD
        splits, tensor_train_aug, tensor_test_norm = build_splits_and_transforms(
            root=args.dataset_root, num_workers=args.num_workers, batch_size=args.batch_size
        )
        args.data_mean = CIFAR_MEAN
        args.data_std = CIFAR_STD

    elif args.dataset == 'split_bloodmnist':
        from data.split_bloodmnist import build_splits_and_transforms, BLOOD_MEAN, BLOOD_STD
        splits, tensor_train_aug, tensor_test_norm = build_splits_and_transforms(
            root=args.dataset_root, num_workers=args.num_workers, batch_size=args.batch_size
        )
        args.data_mean = BLOOD_MEAN
        args.data_std = BLOOD_STD

    elif args.dataset == 'split_camelyon17':
        from data.split_camelyon17 import build_splits_and_transforms, CAMELYON_MEAN, CAMELYON_STD
        splits, tensor_train_aug, tensor_test_norm = build_splits_and_transforms(
            root=args.dataset_root, num_workers=args.num_workers, batch_size=args.batch_size
        )
        args.data_mean = CAMELYON_MEAN
        args.data_std = CAMELYON_STD
        # IMPORTANT: Camelyon is binary (2 classes), but ER-ACE usually expects
        # the total number of classes if the output head is shared.
        # Since classes are always 0/1, we set this to 2.
        args.num_classes_total = 2
    else:
        raise ValueError(f'Unknown dataset {args.dataset}')

    # infer metadata
    all_classes = sorted({c for ts in splits for c in ts.classes})
    args.num_classes_total = len(all_classes)
    args.classes_per_task = len(splits[0].classes) if len(splits) else 0
    return splits, tensor_train_aug, tensor_test_norm

def build_backbone(args):
    if args.model == 'resnet18':
        from models.resnet import resnet18_cifar as ctor
        return ctor(num_classes=args.num_classes_total)
    elif args.model == 'resnet101':
        from models.resnet import resnet101_cifar as ctor
        return ctor(num_classes=args.num_classes_total)
    elif args.model == 'fastvit_s12':
        from models.fastvit import fastvit_s12_cifar as ctor
        return ctor(num_classes=args.num_classes_total)
    else:
        raise ValueError(f'Unknown model {args.model}')

def build_algo(args, backbone, transform):
    loss = nn.CrossEntropyLoss()
    if args.algo == 'er':
        from models.er import Er as Algo
    elif args.algo == 'er_ace':
        from models.er_ace import ErACE as Algo
    elif args.algo == 'derpp':
        from models.derpp import Derpp as Algo
    else:
        raise ValueError(f'Unknown algo {args.algo}')
    return Algo(backbone, loss, args, transform=transform)

def set_random_seed(seed: int):
    """
    Fixes the seeds for reproducibility across Python, NumPy, and PyTorch.
    """
    print(f"[{seed}] Setting global random seed...")

    # 1. Python standard library
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    # 2. NumPy
    np.random.seed(seed)

    # 3. PyTorch (CPU + GPU)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-GPU

    # 4. CuDNN (Deterministic mode)
    # This is CRITICAL. Without this, convolution results can vary slightly.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class _CountTransform:
    """Wraps a transform to count calls; used only in --debug mode."""
    def __init__(self, t):
        self.t = t
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return self.t(x)


def main():
    parser = build_parser()
    args = parser.parse_args()
    set_random_seed(args.seed)

    # Resolve device
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Dataset
    task_splits, tensor_train_aug, tensor_test_norm = build_dataset_and_transforms(args)

    # Optional: wrap replay transform to count usage in --debug
    if getattr(args, 'debug', False):
        tensor_train_aug = _CountTransform(tensor_train_aug)
        total_train = 0
        print("========== DATA DEBUG ==========")
        for ts in task_splits:
            n = len(ts.train_loader.dataset)
            total_train += n
            exp_steps = (n + args.batch_size - 1) // args.batch_size
            print(f"[DBG] Task {ts.task_id:02d} classes={ts.classes} "
                  f"train_size={n} ~steps/epoch={exp_steps}")
        print(f"[DBG] Total train items across tasks: {total_train}")
        print("================================")

    # Model and algorithm
    backbone = build_backbone(args)
    model = build_algo(args, backbone, transform=tensor_train_aug).to(args.device)

    # Train (returns per-task accuracies, R-matrix, CL metrics, optional robust traces)
    results = continual_train(
        model=model,
        task_splits=task_splits,
        tensor_test_norm=tensor_test_norm,
        epochs=args.epochs,
        device=args.device,
    )
    acc_matrix = results['acc_after_each_task']
    cl_metrics = results['metrics']

    # Report
    print("\n=== ACCURACY (test) AFTER EACH TASK ===")
    for t, a in enumerate(acc_matrix):
        print(f"After Task {t+1}: Top-1 = {a:.2f}%")

    print("\n=== CONTINUAL-LEARNING METRICS (final) ===")
    print(f"Final ACC (avg over tasks): {cl_metrics['acc_final']:.2f}%")
    print(f"BWT:                         {cl_metrics['bwt']:.2f}")
    print(f"Forgetting:                  {cl_metrics['forgetting']:.2f}")
    print(f"FWT:                         {cl_metrics['fwt']:.2f}")

    # Optional robust accuracy under SPA-AT (training-time robust eval)
    if 'robust_acc_after_each_task' in results:
        print("\n=== ROBUST ACCURACY (SPA-AT) AFTER EACH TASK ===")
        for t, a in enumerate(results['robust_acc_after_each_task']):
            print(f"After Task {t+1}: Adv Top-1 = {a:.2f}%")

    # SPA evaluation-only mode (works with baseline or SPA-AT)
    if getattr(args, 'spa_eval', False) and 'spa_eval_acc_after_each_task' in results:
        print("\n=== SPA-EVAL: ACCURACY UNDER SPA ATTACK AFTER EACH TASK ===")
        for t, a in enumerate(results['spa_eval_acc_after_each_task']):
            print(f"After Task {t+1}: SPA-Eval Top-1 = {a:.2f}%")

    # If debug: show how many times the replay transform ran (via Buffer sampling)
    if getattr(args, 'debug', False) and hasattr(tensor_train_aug, 'calls'):
        print(f"[DBG] Replay transform calls (across training): {tensor_train_aug.calls}")

    # Save final model checkpoint (after all tasks are done)
    save_path = getattr(args, 'save_model_path', '')
    if not save_path:
        save_path = os.path.join(
            'checkpoints',
            f"{args.dataset}_{args.algo}_{args.model}_seed{args.seed}.pt"
        )

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    ckpt = {
        'dataset': args.dataset,
        'model': args.model,
        'algo': args.algo,
        'seed': args.seed,
        'args': vars(args),
        'model_state_dict': model.state_dict(),
    }
    if hasattr(model, 'opt'):
        ckpt['optimizer_state_dict'] = model.opt.state_dict()
    torch.save(ckpt, save_path)
    print(f"[INFO] Saved final model checkpoint to: {save_path}")

if __name__ == "__main__":
    main()