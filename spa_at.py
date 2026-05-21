# spa_at.py

from __future__ import annotations
from typing import Optional, Tuple, Callable

import torch
from torch import nn

DEBUG_PREFIX = "[SPA-AT DEBUG]"


# -------------------------------------------------------------------------
# Color-space helpers (RGB <-> YCbCr)
# -------------------------------------------------------------------------

def _mean_std_tensors(
    data_mean: Tuple[float, float, float],
    data_std: Tuple[float, float, float],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(data_mean, device=device, dtype=dtype).view(1, -1, 1, 1)
    std = torch.tensor(data_std, device=device, dtype=dtype).view(1, -1, 1, 1)
    return mean, std


def _rgb_to_ycbcr_01(x_rgb: torch.Tensor, offset: float = 0.5) -> torch.Tensor:
    """Convert RGB->YCbCr for inputs in [0, 1] (full-range style).

    Args:
        x_rgb: (B, 3, H, W) float tensor (typically in [0,1]).
        offset: chroma offset (0.5 for [0,1] range).

    Returns:
        ycbcr: (B, 3, H, W) tensor.
    """
    if x_rgb.dim() != 4 or x_rgb.size(1) != 3:
        raise ValueError(f"_rgb_to_ycbcr_01 expects (B,3,H,W), got {tuple(x_rgb.shape)}")

    r = x_rgb[:, 0:1]
    g = x_rgb[:, 1:2]
    b = x_rgb[:, 2:3]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + offset
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + offset

    return torch.cat([y, cb, cr], dim=1)


def _ycbcr_to_rgb_01(x_ycbcr: torch.Tensor, offset: float = 0.5) -> torch.Tensor:
    """Convert YCbCr->RGB for tensors produced by _rgb_to_ycbcr_01.

    Args:
        x_ycbcr: (B, 3, H, W) tensor.
        offset: chroma offset used in the forward transform.

    Returns:
        x_rgb: (B, 3, H, W) tensor.
    """
    if x_ycbcr.dim() != 4 or x_ycbcr.size(1) != 3:
        raise ValueError(f"_ycbcr_to_rgb_01 expects (B,3,H,W), got {tuple(x_ycbcr.shape)}")

    y = x_ycbcr[:, 0:1]
    cb = x_ycbcr[:, 1:2] - offset
    cr = x_ycbcr[:, 2:3] - offset

    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb

    return torch.cat([r, g, b], dim=1)


# -------------------------------------------------------------------------
# Real FFT helpers (rFFT threat model)
# -------------------------------------------------------------------------

def rfft2c(x: torch.Tensor) -> torch.Tensor:
    """Real 2D Fourier transform over the last two dims.

    Input:  (B, C, H, W), real
    Output: (B, C, H, W//2+1), complex
    """
    return torch.fft.rfft2(x)


def irfft2c(X: torch.Tensor, s: Tuple[int, int]) -> torch.Tensor:
    """Inverse real 2D Fourier transform.

    Input:  (B, C, H, W//2+1), complex
    Output: (B, C, H, W), real
    """
    return torch.fft.irfft2(X, s=s)


def _rfft2_phase_defined_mask(
    H: int,
    W: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Binary mask for rFFT2 bins where phase is well-defined.

    For real-valued signals, bins that are self-conjugate are purely real:
      k0 in {0, H/2(if even)}, k1 in {0, W/2(if even)}.
    Their phase is undefined / numerically unstable, so we freeze them.

    Returns:
        mask: float tensor in {0,1} with shape (1,1,H,W//2+1),
              where 1 indicates phase-defined (can be updated).
    """
    Wr = W // 2 + 1
    undef = torch.zeros((H, Wr), device=device, dtype=torch.bool)

    # DC
    undef[0, 0] = True

    # Nyquist along width (only if W even, which implies Wr-1 == W/2)
    if (W % 2) == 0:
        undef[0, Wr - 1] = True

    # Nyquist along height (only if H even)
    if (H % 2) == 0:
        undef[H // 2, 0] = True
        if (W % 2) == 0:
            undef[H // 2, Wr - 1] = True

    return (~undef).to(dtype=dtype).view(1, 1, H, Wr)


# -------------------------------------------------------------------------
# Phase saliency mask (QuantileNorm)
# -------------------------------------------------------------------------

def quantile_norm(S: torch.Tensor, q: float = 0.9) -> torch.Tensor:
    """Quantile-based normalization into [0,1].

    Given non-negative saliency S, compute a per-(B,C) threshold at quantile q,
    then linearly scale values above the threshold into [0,1]:

        t = quantile(S, q)
        M = clip((S - t) / (max(S) - t), 0, 1)

    Args:
        S: (B, C, H, Wf) non-negative saliency.
        q: quantile in [0,1). Higher -> more selective.

    Returns:
        M: (B, C, H, Wf) in [0,1].
    """
    if not (0.0 <= float(q) < 1.0):
        raise ValueError(f"quantile q must be in [0,1), got {q}")

    B, C, H, Wf = S.shape
    S_flat = S.view(B, C, -1)

    t = torch.quantile(S_flat, q, dim=-1, keepdim=True)
    max_v = S_flat.max(dim=-1, keepdim=True)[0]

    eps = 1e-12
    denom = (max_v - t).clamp_min(eps)
    M = ((S_flat - t) / denom).clamp(0.0, 1.0)

    return M.view(B, C, H, Wf)


def spectral_mask(
    S: torch.Tensor,
    mask_type: str = "soft",
    topk_frac: float = 0.05,
    q: float = 0.9,
) -> torch.Tensor:
    """Build the phase-saliency soft mask M.

    Args:
        S:          phase saliency, shape (B, C, H, Wf)
        mask_type:  'hard' -> binary top-k, 'soft' -> quantile-normalized weights in [0,1]
        topk_frac:  fraction of bins to keep in 'hard' mode
        q:          quantile for 'soft' mode (QuantileNorm)

    Returns:
        M: (B, C, H, Wf) in [0,1]
    """
    B, C, H, Wf = S.shape
    N = H * Wf

    if mask_type == "none":
        return torch.ones_like(S)

    if mask_type == "hard":
        # Binary mask: keep only top-k frequencies
        k = max(1, int(topk_frac * N))
        S_flat = S.view(B, C, -1)
        _, topk_idx = torch.topk(S_flat, k, dim=-1)
        M_flat = torch.zeros_like(S_flat)
        M_flat.scatter_(dim=-1, index=topk_idx, value=1.0)
        return M_flat.view(B, C, H, Wf)

    if mask_type == "soft":
        return quantile_norm(S, q=q)

    raise ValueError(f"Unknown mask_type: {mask_type}")


# -------------------------------------------------------------------------
# Implicit phase gradient proxy
# -------------------------------------------------------------------------

def implicit_phase_grad(G_freq: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Compute the implicit phase gradient proxy g_phi = Imag(G ⊙ X*)."""
    interaction = G_freq * torch.conj(X)
    grad_phi = interaction.imag
    return grad_phi


def phase_grad(
    G_freq: torch.Tensor,
    X: torch.Tensor,
    mode: str = "implicit",
    naive_eps: float = 1e-12,
) -> torch.Tensor:
    """Phase gradient used by SPA.

    Args:
        G_freq: gradient dL/dX (complex), shape (B,C,H,Wf)
        X:      current spectrum (complex), shape (B,C,H,Wf)
        mode:   'implicit' (paper/default) or 'naive' (ablation)
        naive_eps: stability epsilon for the 'naive' mode

    Returns:
        g_phi: real tensor, shape (B,C,H,Wf)
    """
    g_phi = implicit_phase_grad(G_freq, X)
    if mode == "implicit":
        return g_phi
    if mode == "naive":
        # Intentionally less stable variant: scales by 1/|X|^2
        denom = (X.real ** 2 + X.imag ** 2).clamp_min(float(naive_eps))
        return g_phi / denom
    raise ValueError(f"Unknown phase_grad mode: {mode}")


def amplitude_grad(G_freq: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Amplitude gradient dL/dA for X = A * exp(i * phi).

    For real-valued losses, a convenient real proxy is:
        dL/dA = Re(G * exp(-i * phi)).
    """
    return (G_freq * torch.exp(-1j * phi)).real


# -------------------------------------------------------------------------
# One SPA Phase-PGD step (updates Delta_phi, with projection)
# -------------------------------------------------------------------------

def spa_phase_step(
    model: nn.Module,
    A: torch.Tensor,
    phi0: torch.Tensor,
    delta_phi: torch.Tensor,
    delta_A: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
    step_size_phi: float,
    eps_phi: float,
    step_size_amp: float,
    eps_amp: float,
    spectral_mode: str,
    phase_grad_mode: str,
    naive_phase_eps: float,
    mask_type: str,
    topk_frac: float,
    q: float,
    phase_defined: torch.Tensor,
    spatial_size: Tuple[int, int],
    clamp_min: Optional[float] = None,
    clamp_max: Optional[float] = None,
    reconstruct_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    debug: bool = False,
    debug_step_idx: Optional[int] = None,
    debug_tag: str = "",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single projected sign step in the Fourier domain.

    This function supports the following ablations via `spectral_mode`:
      - 'phase'            : update phase only (paper default)
      - 'amplitude'        : update amplitude only
      - 'phase_amplitude'  : update both
    """
    mode = str(spectral_mode).lower()
    if mode in ("phase_amp", "phase+amplitude", "phase_and_amplitude", "both"):
        mode = "phase_amplitude"
    if mode not in ("phase", "amplitude", "phase_amplitude"):
        raise ValueError(f"Unknown spectral_mode: {spectral_mode}")

    update_phase = mode in ("phase", "phase_amplitude")
    update_amp = mode in ("amplitude", "phase_amplitude")

    # Current amplitude / phase
    A_cur = A
    if update_amp:
        A_cur = (A + delta_A).clamp_min(0.0)

    phi_cur = phi0
    if update_phase:
        phi_cur = phi0 + delta_phi

    # Build current spectrum
    X = (A_cur * torch.exp(1j * phi_cur)).detach().clone().requires_grad_(True)

    # Reconstruct to model space
    x_adv = irfft2c(X, s=spatial_size) if reconstruct_fn is None else reconstruct_fn(X)
    if clamp_min is not None and clamp_max is not None:
        x_adv = x_adv.clamp(clamp_min, clamp_max)

    logits = model(x_adv)
    loss = criterion(logits, y)

    # Gradient w.r.t. spectrum
    (G_freq,) = torch.autograd.grad(loss, X, create_graph=False)

    # Gradients for phase and/or amplitude
    g_phi = torch.zeros_like(delta_phi)
    g_A = torch.zeros_like(delta_A)

    if update_phase:
        g_phi = phase_grad(G_freq, X, mode=str(phase_grad_mode).lower(), naive_eps=float(naive_phase_eps))
        g_phi = g_phi * phase_defined

    if update_amp:
        g_A = amplitude_grad(G_freq, phi_cur)
        # Use the same phase_defined mask so the ablation stays within the same set of rFFT bins
        g_A = g_A * phase_defined

    # Saliency-guided mask (paper) or none (ablation)
    sal = g_phi.abs() + g_A.abs()
    M = spectral_mask(sal, mask_type=mask_type, topk_frac=topk_frac, q=q)

    # Updates
    if update_phase:
        phase_dir = g_phi.sign()
        step_phi = float(step_size_phi) * M * phase_dir
        delta_phi_next = delta_phi + step_phi
        delta_phi_next = delta_phi_next.clamp(-float(eps_phi), float(eps_phi))
        delta_phi_next = delta_phi_next * phase_defined
    else:
        step_phi = torch.zeros_like(delta_phi)
        delta_phi_next = delta_phi.detach()

    if update_amp:
        amp_dir = g_A.sign()
        step_amp = float(step_size_amp) * M * amp_dir
        delta_A_next = delta_A + step_amp
        delta_A_next = delta_A_next.clamp(-float(eps_amp), float(eps_amp))
        delta_A_next = delta_A_next * phase_defined
    else:
        step_amp = torch.zeros_like(delta_A)
        delta_A_next = delta_A.detach()

    if debug:
        step_str = f"step={debug_step_idx}" if debug_step_idx is not None else "step=?"
        prefix = f"{DEBUG_PREFIX} {debug_tag} {step_str}"
        with torch.no_grad():
            mean_step_phi = step_phi.abs().mean().item()
            max_step_phi = step_phi.abs().max().item()
            mean_delta_phi = delta_phi_next.abs().mean().item()
            max_delta_phi = delta_phi_next.abs().max().item()

            mean_step_amp = step_amp.abs().mean().item() if update_amp else 0.0
            max_step_amp = step_amp.abs().max().item() if update_amp else 0.0
            mean_delta_amp = delta_A_next.abs().mean().item() if update_amp else 0.0
            max_delta_amp = delta_A_next.abs().max().item() if update_amp else 0.0
            print(
                f"{prefix} Phase Step |mean|={mean_step_phi:.4e}, |max|={max_step_phi:.4e} | "
                f"Delta_phi |mean|={mean_delta_phi:.4e}, |max|={max_delta_phi:.4e}"
            )
            if update_amp:
                print(
                    f"{prefix} Amp Step   |mean|={mean_step_amp:.4e}, |max|={max_step_amp:.4e} | "
                    f"Delta_A   |mean|={mean_delta_amp:.4e}, |max|={max_delta_amp:.4e}"
                )

    return delta_phi_next.detach(), delta_A_next.detach()


# -------------------------------------------------------------------------
# Attack loop
# -------------------------------------------------------------------------

def spa_at_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
    num_steps: int = 3,
    step_size_phi: float = 0.1,
    eps_phi: Optional[float] = None,
    spectral_mode: str = "phase",
    step_size_amp: Optional[float] = None,
    eps_amp: Optional[float] = None,
    phase_grad_mode: str = "implicit",
    naive_phase_eps: float = 1e-12,
    mask_q: float = 0.9,
    mask_type: str = "soft",
    topk_frac: float = 0.05,
    clamp_min: Optional[float] = None,
    clamp_max: Optional[float] = None,
    random_init_phase: bool = False,
    debug: bool = False,
    debug_steps: int = 1,
    debug_tag: str = "",
    color_mode: str = "ycbcr",
    data_mean: Optional[Tuple[float, float, float]] = None,
    data_std: Optional[Tuple[float, float, float]] = None,
) -> torch.Tensor:
    """SPA-AT adversarial example generator (paper-matching)."""
    cm = str(color_mode).lower()
    if cm == "ycrcb":
        cm = "ycbcr"
    if cm == "ycrcb_all":
        cm = "ycbcr_all"
    if cm not in ("rgb", "ycbcr", "ycbcr_all"):
        raise ValueError(f"Unknown color_mode for SPA-AT: {color_mode}")

    # Backward-compatible default: if eps not provided, use K * alpha
    if eps_phi is None:
        eps_phi = float(step_size_phi) * float(max(1, num_steps))

    if step_size_amp is None:
        step_size_amp = float(step_size_phi)
    if eps_amp is None:
        eps_amp = float(step_size_amp) * float(max(1, num_steps))

    B, C, H, W = x.shape
    spatial_size = (H, W)

    reconstruct_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None

    if cm == "rgb":
        # (Ablation) attack in model space per RGB channel using rFFT2
        X0 = rfft2c(x)
        phase_defined = _rfft2_phase_defined_mask(H, W, device=x.device, dtype=x.dtype)
        finalize = lambda X_in: irfft2c(X_in, s=spatial_size)

    elif cm == "ycbcr":
        # Y-only attack in YCbCr space (paper default).
        if data_mean is None or data_std is None:
            raise ValueError("spa_at_attack(color_mode='ycbcr') requires data_mean and data_std")

        mean_t, std_t = _mean_std_tensors(data_mean, data_std, device=x.device, dtype=x.dtype)

        # Convert normalized -> RGB([0,1]) then to YCbCr
        x_rgb = (x * std_t + mean_t).clamp(0.0, 1.0)
        ycbcr = _rgb_to_ycbcr_01(x_rgb)
        y_chan = ycbcr[:, 0:1]
        cbcr = ycbcr[:, 1:3].detach()  # keep chroma fixed

        X0 = rfft2c(y_chan)
        phase_defined = _rfft2_phase_defined_mask(H, W, device=x.device, dtype=x.dtype)

        def reconstruct_fn(X_in: torch.Tensor) -> torch.Tensor:
            # Y (adv) -> RGB([0,1]) -> normalized model space
            y_adv = irfft2c(X_in, s=spatial_size)
            ycbcr_adv = torch.cat([y_adv, cbcr], dim=1)
            x_rgb_adv = _ycbcr_to_rgb_01(ycbcr_adv).clamp(0.0, 1.0)
            x_norm_adv = (x_rgb_adv - mean_t) / std_t
            return x_norm_adv

        finalize = lambda X_in: reconstruct_fn(X_in)

    else:
        # YCbCr-all-channels attack (ablation): perturb Y, Cb, Cr.
        if data_mean is None or data_std is None:
            raise ValueError("spa_at_attack(color_mode='ycbcr_all') requires data_mean and data_std")

        mean_t, std_t = _mean_std_tensors(data_mean, data_std, device=x.device, dtype=x.dtype)

        x_rgb = (x * std_t + mean_t).clamp(0.0, 1.0)
        ycbcr = _rgb_to_ycbcr_01(x_rgb)

        X0 = rfft2c(ycbcr)
        phase_defined = _rfft2_phase_defined_mask(H, W, device=x.device, dtype=x.dtype)

        def reconstruct_fn(X_in: torch.Tensor) -> torch.Tensor:
            ycbcr_adv = irfft2c(X_in, s=spatial_size)
            x_rgb_adv = _ycbcr_to_rgb_01(ycbcr_adv).clamp(0.0, 1.0)
            x_norm_adv = (x_rgb_adv - mean_t) / std_t
            return x_norm_adv

        finalize = lambda X_in: reconstruct_fn(X_in)

    # Fixed amplitude and initial phase
    A = torch.abs(X0)
    phi0 = torch.angle(X0)

    # Accumulated phase offset (Delta_phi)
    delta_phi = torch.zeros_like(phi0)

    # Accumulated amplitude offset (Delta_A)
    delta_A = torch.zeros_like(A)

    # Broadcast phase_defined to match (B,C,H,Wf)
    if phase_defined.shape[1] == 1 and phi0.shape[1] != 1:
        phase_defined = phase_defined.expand(1, phi0.shape[1], -1, -1)
    phase_defined = phase_defined.to(device=x.device, dtype=phi0.dtype)

    if random_init_phase:
        # Random init within the threat set
        delta_phi = torch.empty_like(delta_phi).uniform_(-float(eps_phi), float(eps_phi))
        delta_phi = delta_phi * phase_defined

    was_training = model.training
    model.eval()

    with torch.enable_grad():
        for step_idx in range(int(num_steps)):
            step_debug = debug and (step_idx < int(debug_steps))
            delta_phi, delta_A = spa_phase_step(
                model=model,
                A=A,
                phi0=phi0,
                delta_phi=delta_phi,
                delta_A=delta_A,
                y=y,
                criterion=criterion,
                step_size_phi=float(step_size_phi),
                eps_phi=float(eps_phi),
                step_size_amp=float(step_size_amp),
                eps_amp=float(eps_amp),
                spectral_mode=spectral_mode,
                phase_grad_mode=phase_grad_mode,
                naive_phase_eps=float(naive_phase_eps),
                mask_type=mask_type,
                topk_frac=float(topk_frac),
                q=float(mask_q),
                phase_defined=phase_defined,
                spatial_size=spatial_size,
                clamp_min=clamp_min,
                clamp_max=clamp_max,
                reconstruct_fn=reconstruct_fn,
                debug=step_debug,
                debug_step_idx=step_idx,
                debug_tag=debug_tag,
            )

    if was_training:
        model.train()

    # Final reconstruction
    mode = str(spectral_mode).lower()
    if mode in ("phase_amp", "phase+amplitude", "phase_and_amplitude", "both"):
        mode = "phase_amplitude"
    update_phase = mode in ("phase", "phase_amplitude")
    update_amp = mode in ("amplitude", "phase_amplitude")

    A_final = A
    if update_amp:
        A_final = (A + delta_A).clamp_min(0.0)

    phi_final = phi0
    if update_phase:
        phi_final = phi0 + delta_phi

    X_final = A_final * torch.exp(1j * phi_final)
    x_adv = finalize(X_final)

    if clamp_min is not None and clamp_max is not None:
        x_adv = x_adv.clamp(clamp_min, clamp_max)

    return x_adv


# -------------------------------------------------------------------------
# Curriculum scheduler for SPA-AT (per-epoch)
# -------------------------------------------------------------------------

def spa_scheduler(
    epoch: int,
    warmup_epochs: int,
    rampup_epochs: int,
    step_size_max: float,
    lambda_adv_max: float,
    step_size_init: float = 0.02,
    lambda_adv_init: float = 0.1,
) -> Tuple[float, float]:
    """
    Curriculum schedule for SPA-AT (mirrors your non-CL training):

    Phase 1: epoch < warmup_epochs
        -> step_size = 0, lambda_adv = 0 (pure clean)

    Phase 2: warmup_epochs <= epoch < warmup_epochs + rampup_epochs
        -> linear ramp from (step_size_init, lambda_adv_init) to (step_size_max, lambda_adv_max)

    Phase 3: epoch >= warmup_epochs + rampup_epochs
        -> step_size = step_size_max, lambda_adv = lambda_adv_max
    """
    # Phase 1: clean training only
    if epoch < warmup_epochs:
        return 0.0, 0.0

    # Phase 3: full-strength SPA-AT
    if epoch >= warmup_epochs + rampup_epochs:
        return step_size_max, lambda_adv_max

    # Phase 2: linear ramp-up
    progress = (epoch - warmup_epochs) / float(rampup_epochs)

    cur_step = step_size_init + progress * (step_size_max - step_size_init)
    cur_lambda = lambda_adv_init + progress * (lambda_adv_max - lambda_adv_init)

    return float(cur_step), float(cur_lambda)