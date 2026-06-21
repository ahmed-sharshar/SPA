# SPA-AT Continual Learning

This repository contains a PyTorch implementation of This is the official implementation of "SPA-AT: Robust Continual Learning through Stable Phase Spectrum based Adversarial Training" Paper. The code supports standard
experience replay baselines, ER-ACE, DER++, SPA-AT, pixel-space PGD adversarial
training, a PAD-style phase proxy, and spectral ablations used to evaluate the
role of phase, amplitude, saliency allocation, and color space.

<img width="1457" height="531" alt="spa" src="https://github.com/user-attachments/assets/c6dd34bc-0dcb-412f-b000-3e2ee89d98a2" />

The main entry point is `main.py`. Experiments are organized as task-incremental
streams over split CIFAR-10, split CIFAR-100, split Tiny-ImageNet, split
BloodMNIST, CORe50, and a hospital-domain split of Camelyon17.

## Repository Layout

```text
.
|-- main.py                         # CLI entry point
|-- train.py                        # Continual training loop and evaluation
|-- spa_at.py                       # SPA attack, scheduler, spectral augmentations
|-- data/
|   |-- split_cifar10.py            # 5 tasks, 2 classes/task
|   |-- split_cifar100.py           # 20 tasks, 5 classes/task
|   |-- split_tinyimagenet.py       # 20 tasks, 10 classes/task
|   |-- split_bloodmnist.py         # 4 tasks, 2 classes/task
|   `-- split_camelyon17.py         # 5 hospital/domain tasks, binary labels
|-- models/
|   |-- er.py                       # Experience Replay
|   |-- er_ace.py                   # ER-ACE
|   |-- derpp.py                    # DER++
|   |-- resnet.py                   # ResNet backbones
|   `-- fastvit.py                  # FastViT wrapper
|-- utils/
|   |-- args.py                     # Command-line arguments
|   |-- buffer.py                   # Reservoir replay buffer
|   |-- metrics.py                  # CL metrics and SPA robust evaluation
```

## Environment Setup

The code was tested with Python 3.12, PyTorch 2.8, TorchVision 0.23, CUDA 12.9,
NumPy 2.2, MedMNIST 3.0, and WILDS 2.0.

Creating a fresh environment:

```bash
conda create -n spa-at python=3.12 -y
conda activate spa-at

# Select the PyTorch build that matches your CUDA installation.
# This command matches the environment used during development.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu129

pip install numpy pillow tqdm matplotlib medmnist wilds pandas
```

If you are on CPU-only hardware, install the CPU PyTorch wheels instead and pass
`--device cpu` when running experiments.

## Data Preparation

By default, the code reads and writes datasets under `./data`. Use
`--dataset_root /path/to/data` to store datasets elsewhere.

Large datasets, checkpoints, and logs should not be committed to Git.

| Dataset flag | Expected data under `--dataset_root` | Source / preparation |
| --- | --- | --- |
| `split_cifar10` | `cifar-10-batches-py/` | Downloaded automatically by TorchVision from the official CIFAR page: https://www.cs.toronto.edu/~kriz/cifar.html |
| `split_cifar100` | `cifar-100-python/` | Downloaded automatically by TorchVision from the official CIFAR page: https://www.cs.toronto.edu/~kriz/cifar.html |
| `split_tinyimagenet` | `tiny-imagenet-200/` and optionally `tiny-imagenet-200.zip` | Downloaded automatically by `data/split_tinyimagenet.py` from the Stanford CS231n Tiny-ImageNet URL, with a Zenodo fallback. Official archive URL: http://cs231n.stanford.edu/tiny-imagenet-200.zip |
| `split_core50` | `core50/`, `core50_128x128/`, or the extracted CORe50 archive expected by your local wrapper | Download manually from the official CORe50 page: https://vlomonaco.github.io/core50/. CORe50 is a continual object-recognition benchmark with 50 objects across 10 categories.|
| `split_bloodmnist` | `bloodmnist.npz` | Downloaded automatically by MedMNIST. Project page: https://medmnist.com/ |
| `split_camelyon17` | `camelyon17_v1.0/` | Must already exist locally because this wrapper calls WILDS with `download=False`. Download once with WILDS or prepare from the official Camelyon/WILDS sources. WILDS: https://wilds.stanford.edu/datasets/ and Camelyon17: https://camelyon17.grand-challenge.org/Data/ |

To download Camelyon17 through WILDS before running this project:

```bash
python - <<'PY'
from wilds import get_dataset
get_dataset(dataset="camelyon17", root_dir="./data", download=True)
PY
```

Then run this repository with:

```bash
--dataset split_camelyon17 --dataset_root ./data
```

The Camelyon17 wrapper splits that subset 80/20 into train/test, resizes patches to 64x64, and treats the five hospitals
as five domain-incremental tasks with binary labels.

## Supported Experiments

Datasets:

```text
split_cifar10
split_cifar100
split_tinyimagenet
split_core50
split_bloodmnist
split_camelyon17
```

`split_core50` requires adding/registering a matching `data/split_core50.py`
dataset wrapper before it can be used with `main.py`.

Backbones:

```text
resnet18
resnet101
fastvit_s12
```

Continual learning algorithms:

```text
er
er_ace
derpp
```

Adversarial or spectral training modes:

```text
Baseline replay only:              --use_spa_at False
SPA-AT:                            --use_spa_at True --adv_train_mode spa
Pixel-space PGD-AT:                --use_spa_at True --adv_train_mode pgd
PAD-style phase proxy:             --use_spa_at True --adv_train_mode pad_proxy
Non-adversarial amplitude mixup:   --use_spa_at False --spa_nonadv_amp_mode mixup
Non-adversarial amplitude random:  --use_spa_at False --spa_nonadv_amp_mode rand
Non-adversarial phase random:      --use_spa_at False --spa_nonadv_phase_mode rand
```

Use only one adversarial or non-adversarial spectral mode at a time.

## Basic Usage

### Baseline ER-ACE on Split CIFAR-100

```bash
python main.py \
  --dataset split_cifar100 \
  --model resnet18 \
  --algo er_ace \
  --epochs 30 \
  --batch_size 32 \
  --buffer_size 500 \
  --device cuda
```

This trains ER-ACE without SPA-AT. The script prints accuracy after each task,
final continual-learning metrics, and saves a checkpoint under `checkpoints/`
unless `--save_model_path` is provided.

### SPA-AT on Split CIFAR-100

```bash
python main.py \
  --dataset split_cifar100 \
  --model resnet18 \
  --use_spa_at True \
  --spa_color_mode ycbcr \
  --algo er_ace \
  --epochs 30 \
  --batch_size 32 \
  --buffer_size 500 \
  --spa_steps 4 \
  --spa_step_size 0.1 \
  --spa_mask_type soft \
  --spa_robust_eval \
  --device cuda
```

This enables SPA-AT during training and evaluates robust accuracy under the same
SPA attack after every task.

### Baseline Training With SPA Evaluation Only

Use `--spa_eval` when you want to train a clean baseline but still evaluate it
under the SPA attack after each task:

```bash
python main.py \
  --dataset split_cifar100 \
  --model resnet18 \
  --algo er_ace \
  --epochs 30 \
  --batch_size 32 \
  --buffer_size 500 \
  --spa_eval \
  --spa_color_mode ycbcr \
  --spa_steps 4 \
  --spa_step_size 0.1 \
  --spa_mask_type soft \
  --device cuda
```

For fair robust comparisons, always evaluate all methods with the same attack
configuration: same `--spa_steps`, `--spa_step_size`, `--spa_mask_type`,
`--spa_topk_frac`, `--spa_color_mode`, and `--spa_eps_phi` if used.

### Component Ablations

Start from the SPA-AT command and change one option at a time:

```text
Amplitude only:                 --spa_spectral_mode amplitude
Phase + amplitude:              --spa_spectral_mode phase_amplitude
No saliency mask:               --spa_mask_type none
Hard saliency mask:             --spa_mask_type hard
RGB frequency space:            --spa_color_mode rgb
All YCbCr channels:             --spa_color_mode ycbcr_all
Naive angle-based phase update: --spa_phase_grad_mode naive
```

## Robust Evaluation Notes

There are two robust-evaluation flags:

```text
--spa_robust_eval
```

Runs robust evaluation after tasks for SPA-AT and scheduled spectral augmentation
training modes. Use `--spa_robust_eval_every N` to evaluate every `N` tasks.

```text
--spa_eval
```

Runs SPA evaluation only after each task without changing training. This is the
right flag for evaluating a clean baseline under SPA attack.

Per-epoch robust evaluation is expensive and disabled by default. Enable it only
when needed:

```bash
--spa_robust_eval_epochs
```

```

## Outputs

The training script reports:

```text
Accuracy after each task
Final ACC
BWT
Forgetting
FWT
Optional robust accuracy under SPA attack
```

Checkpoints are saved to:

```text
checkpoints/{dataset}_{algo}_{model}_seed{seed}.pt
```

or to the path passed with:

```bash
--save_model_path path/to/checkpoint.pt
```

## Practical Notes

- Pass `--device cuda`, `--device auto`, or `--device cpu` explicitly. The local
  development machine may have multiple GPUs, but a single-GPU machine should
  avoid hard-coded CUDA indices.
- `--spa_color_mode ycbcr` is the default SPA setting: it perturbs the luminance
  channel and keeps chroma fixed.
- `--spa_steps_replay` can be used to choose a different attack length for replay
  batches. If omitted, replay uses `--spa_steps`.
- `--spa_eps_phi` sets the phase perturbation budget in radians. If omitted, the
  code uses `spa_steps * spa_step_size`.
- For five-seed reporting, repeat commands with `--seed 1`, `--seed 2`, etc.,
  and save logs/checkpoints to seed-specific paths.

## Citation

If this repository accompanies a paper, cite the corresponding SPA-AT paper and
the datasets used in your experiments. Dataset source pages:

- CIFAR-10/100: https://www.cs.toronto.edu/~kriz/cifar.html
- Tiny-ImageNet: http://cs231n.stanford.edu/tiny-imagenet-200.zip
- CORe50: https://vlomonaco.github.io/core50/
- MedMNIST: https://medmnist.com/
- WILDS/Camelyon17: https://wilds.stanford.edu/datasets/
- Camelyon17 challenge data: https://camelyon17.grand-challenge.org/Data/
