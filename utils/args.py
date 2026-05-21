import argparse

# Convenience alias so other modules can import ArgumentParser from here
ArgumentParser = argparse.ArgumentParser


def str2bool(v):
    """
    Parse a boolean value from the command line.

    Allows: true/false, yes/no, y/n, 1/0 (case-insensitive).
    """
    if isinstance(v, bool):
        return v
    v = str(v).lower()
    if v in ('yes', 'y', 'true', 't', '1'):
        return True
    if v in ('no', 'n', 'false', 'f', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected (true/false).')


def add_management_args(parser: argparse.ArgumentParser):
    g = parser.add_argument_group('management')
    g.add_argument('--seed', type=int, default=1)
    g.add_argument('--device', type=str, default='cuda:0', choices=['auto', 'cpu', 'cuda'])
    g.add_argument('--num_workers', type=int, default=0)
    g.add_argument('--dataset_root', type=str, default='./data')
    g.add_argument('--save_model_path', type=str, default='',
                   help='Path to save the final trained model checkpoint (saved after all tasks). If empty, a default path under ./checkpoints/ will be used.')


def add_experiment_args(parser: argparse.ArgumentParser):
    g = parser.add_argument_group('experiment')
    g.add_argument('--epochs', type=int, default=10)
    g.add_argument('--batch_size', type=int, default=32)
    g.add_argument('--lr', type=float, default=0.03)
    g.add_argument('--weight_decay', type=float, default=5e-4)
    g.add_argument('--momentum', type=float, default=0.9)
    g.add_argument('--minibatch_size', type=int, default=32,
                   help='Mini-batch size sampled from the buffer for rehearsal.')


def add_rehearsal_args(parser: argparse.ArgumentParser):
    g = parser.add_argument_group('rehearsal')
    g.add_argument(
        '--buffer_size',
        type=int,
        default=500,
        help='Maximum number of examples stored in the rehearsal buffer.',
    )
    # DER++-specific hyperparameters (unused by ER / ER-ACE)
    g.add_argument(
        '--alpha',
        type=float,
        default=0.1,
        help='DER++: penalty weight for the MSE term on buffered logits.',
    )
    g.add_argument(
        '--beta',
        type=float,
        default=1.0,
        help='DER++: penalty weight for the cross-entropy term on buffered labels.',
    )



def add_selection_args(parser: argparse.ArgumentParser):
    g = parser.add_argument_group('selection')
    g.add_argument('--dataset', type=str, default='split_cifar10',
                   choices=['split_cifar10', 'split_cifar100', 'split_bloodmnist', 'split_camelyon17'],
                   help='Which continual dataset split to use.')
    g.add_argument('--model', type=str, default='resnet18',
                   choices=['resnet18', 'resnet101', 'fastvit_s12'],
                   help='Backbone architecture.')
    g.add_argument('--algo', type=str, default='er',
                   choices=['er', 'er_ace', 'derpp'],
                   help='Continual learning method.')
    g.add_argument('--debug', action='store_true',
                   help='Verbose sanity checks, timings, gradient/replay diagnostics.')


def add_adv_args(parser: argparse.ArgumentParser):
    g = parser.add_argument_group('adversarial')

    # SPA-AT training flag (now proper bool)
    g.add_argument('--use_spa_at',
                   type=str2bool,
                   nargs='?',
                   const=True,
                   default=False,
                   help='Enable SPA-AT adversarial training (True/False).')

    g.add_argument('--spa_color_mode', type=str, default='ycbcr',
                   choices=['rgb', 'ycbcr', 'ycrcb', 'ycbcr_all', 'ycrcb_all'],
                   help=(
                       "Color mode for SPA-AT. "
                       "'ycbcr' (default) perturbs luminance only (Y) in YCbCr/YCrCb space and keeps chroma fixed. "
                       "'ycbcr_all' perturbs all YCbCr channels (Y,Cb,Cr). "
                       "'rgb' perturbs all RGB channels in model (normalized) space. "
                       "Aliases: 'ycrcb' -> 'ycbcr', 'ycrcb_all' -> 'ycbcr_all'."
                   ))

    g.add_argument('--spa_spectral_mode', type=str, default='phase',
                   choices=['phase', 'amplitude', 'phase_amplitude'],
                   help=(
                       "Which Fourier components to perturb during SPA-AT. "
                       "'phase' (default) perturbs phase only while clamping amplitude. "
                       "'amplitude' perturbs amplitude only while keeping phase fixed (ablation). "
                       "'phase_amplitude' perturbs both phase and amplitude (ablation)."
                   ))

    g.add_argument('--spa_steps', type=int, default=6,
                   help='Number of SPA-AT inner steps.')

    g.add_argument('--spa_steps_replay', type=int, default=None,
                   help='Optional number of SPA-AT inner steps for replay batches (defaults to spa_steps).')

    g.add_argument('--spa_step_size', type=float, default=0.1,
                   help='Maximum SPA-AT phase step size.')

    g.add_argument('--spa_step_size_amp', type=float, default=None,
                   help=(
                       "Optional amplitude step size for SPA-AT when spa_spectral_mode includes amplitude. "
                       "If None, defaults to spa_step_size (i.e., same step size as phase)."
                   ))

    g.add_argument('--spa_eps_phi', type=float, default=None,
                   help='Phase L_inf budget epsilon_phi (in radians) for SPA Phase-PGD. If None, defaults to spa_steps * spa_step_size.')

    g.add_argument('--spa_eps_amp', type=float, default=None,
                   help=(
                       "Amplitude L_inf budget epsilon_amp for SPA (used when spa_spectral_mode includes amplitude). "
                       "This is an absolute bound in the FFT amplitude domain. "
                       "If None, defaults to spa_steps * spa_step_size_amp (or spa_step_size if spa_step_size_amp is None)."
                   ))

    g.add_argument('--spa_mask_type', type=str, default='soft',
                   choices=['soft', 'hard', 'none'],
                   help=(
                       "SPA-AT spectral mask type. "
                       "'soft' (QuantileNorm) and 'hard' (top-k) implement saliency-guided frequency allocation. "
                       "'none' disables masking (ablation: no frequency allocation)."
                   ))

    g.add_argument('--spa_mask_q', type=float, default=0,
                   help='Quantile q for QuantileNorm(|g_phi|; q) used in soft phase-saliency masking.')

    g.add_argument('--spa_topk_frac', type=float, default=0.2,
                   help='Top-k fraction for hard spectral masks (unused for soft masks).')

    g.add_argument('--spa_clamp_min', type=float, default=None,
                   help='Optional clamp minimum in normalized input space (leave None to disable).')

    g.add_argument('--spa_clamp_max', type=float, default=None,
                   help='Optional clamp maximum in normalized input space (leave None to disable).')

    g.add_argument('--spa_warmup_epochs', type=int, default=20,
                   help='Warmup epochs (clean only) before enabling SPA-AT.')

    g.add_argument('--spa_rampup_epochs', type=int, default=50,
                   help='Ramp-up epochs to go from weak to full SPA-AT.')

    g.add_argument('--spa_lambda_adv', type=float, default=0.6,
                   help='Target weight for adversarial loss in the mixed loss.')

    g.add_argument('--spa_lambda_adv_current', type=float, default=None,
                   help='Optional override for adversarial loss weight on current-task batches; '
                        'defaults to spa_lambda_adv.')

    g.add_argument('--spa_lambda_adv_replay', type=float, default=None,
                   help='Optional override for adversarial loss weight on replay batches; '
                        'defaults to 0.5 * spa_lambda_adv.')

    # evaluation-only SPA mode (no training changes)
    g.add_argument('--spa_eval', action='store_true',
                   help='Run SPA attack as EVALUATION ONLY after each task (no SPA-AT training).')

    g.add_argument('--spa_robust_eval', action='store_true',
                   help='Enable robust evaluation under SPA-AT after tasks.')

    g.add_argument('--spa_robust_eval_every', type=int, default=1,
                   help='Run robust evaluation every N tasks (1 = every task).')

    g.add_argument('--spa_debug', action='store_true',
                   help='Enable SPA-AT debug logging (per-batch statistics).')

    g.add_argument('--spa_debug_batches_per_epoch', type=int, default=1,
                   help='How many batches per epoch to print SPA-AT debug information for.')

    g.add_argument('--spa_debug_steps_per_attack', type=int, default=6,
                   help='How many inner SPA-AT steps to debug per attack.')

    g.add_argument('--spa_phase_grad_mode', type=str, default='implicit',
                   choices=['implicit', 'naive'],
                   help=(
                       "Phase-gradient update rule. "
                       "'implicit' uses the stable complex-domain phase gradient proxy. "
                       "'naive' uses an intentionally less stable angle-based gradient that divides by |S|^2 (ablation)."
                   ))

    g.add_argument('--spa_naive_phase_eps', type=float, default=1e-12,
                   help=(
                       "Stability epsilon used only when spa_phase_grad_mode='naive'. "
                       "Smaller values make the naive update more unstable near low-energy coefficients (for ablation)."
                   ))