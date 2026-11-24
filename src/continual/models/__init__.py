"""Model backbones and classification heads."""
import torch.nn as nn

from src.continual.models.heads import LinearHead, CosineHead, NCMHead
from src.continual.models.mlp import TabularMLP
from src.continual.models.cnn1d import Conv1DNet
from src.continual.models.patch_transformer import PatchTransformer


def build_model(
    modality: str = "tabular",
    input_dim: int = 7,
    num_classes: int = 5,
    head_type: str = "linear",
    latent_dim: int = 64
) -> nn.Module:
    """Builds standardized backbone based on representation modality."""
    if modality in ["tabular", "mlp"]:
        return TabularMLP(
            in_features=input_dim,
            hidden_dim=64,
            latent_dim=latent_dim,
            num_classes=num_classes,
            head_type=head_type
        )
    elif modality in ["spectrum_band", "cnn1d", "spectrum"]:
        return Conv1DNet(
            in_channels=1,
            input_length=input_dim,
            latent_dim=latent_dim,
            num_classes=num_classes,
            head_type=head_type
        )
    elif modality in ["patches", "patch_transformer", "transformer"]:
        return PatchTransformer(
            num_patches=5,
            patch_dim=128,
            embed_dim=64,
            latent_dim=latent_dim,
            num_classes=num_classes,
            head_type=head_type
        )
    else:
        raise ValueError(f"Unknown modality: {modality}")
