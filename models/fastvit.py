import torch.nn as nn

def fastvit_s12_cifar(num_classes: int = 10) -> nn.Module:
    """
    FastViT-S12 from timm, configured for CIFAR classification.
    - pretrained=False (random init)
    - num_classes set to match your continual setup
    FastViT is a ViT-like hybrid optimized for low latency while retaining strong accuracy.
    """
    try:
        import timm
    except Exception as e:
        raise ImportError(
            "timm is required for FastViT. Install with `pip install timm`."
        ) from e

    # Sane default: 'fastvit_s12' (≈9.5M params / 1.8 GMACs on 256x256). Works on 32x32 as well.
    # Other variants you could try later: 'fastvit_t8', 'fastvit_t12', 'fastvit_sa12'.
    model = timm.create_model(
        'fastvit_s12',
        pretrained=False,
        num_classes=num_classes,
        in_chans=3
        # Note: no need to pass img_size; FastViT is conv / hybrid and supports variable resolutions.
    )
    return model
