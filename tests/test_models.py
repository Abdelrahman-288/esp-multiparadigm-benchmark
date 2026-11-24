"""Unit tests for neural network backbones and classifier heads."""
import pytest
import torch

from src.continual.models.mlp import TabularMLP
from src.continual.models.cnn1d import Conv1DNet
from src.continual.models.patch_transformer import PatchTransformer
from src.continual.models.heads import LinearHead, CosineHead, NCMHead


def test_tabular_mlp_forward():
    """Verifies 3-layer MLP forward pass for Representation A."""
    model = TabularMLP(in_features=7, latent_dim=64, num_classes=5)
    x = torch.randn(8, 7)
    logits, feats = model(x, return_features=True)

    assert logits.shape == (8, 5)
    assert feats.shape == (8, 64)


def test_conv1d_forward():
    """Verifies 1D-CNN forward pass for Representation B."""
    model = Conv1DNet(in_channels=1, input_length=256, latent_dim=128, num_classes=5)
    x = torch.randn(4, 256)
    logits, feats = model(x, return_features=True)

    assert logits.shape == (4, 5)
    assert feats.shape == (4, 128)


def test_patch_transformer_forward():
    """Verifies Patch-Transformer forward pass for Representation C."""
    model = PatchTransformer(num_patches=5, patch_dim=128, embed_dim=64, latent_dim=64, num_classes=5)
    x = torch.randn(4, 5, 128)
    logits, feats = model(x, return_features=True)

    assert logits.shape == (4, 5)
    assert feats.shape == (4, 64)


def test_classifier_heads():
    """Verifies Linear, Cosine, and NCM classifier heads."""
    feats = torch.randn(10, 32)
    labels = torch.randint(0, 5, (10,))

    # Linear
    linear = LinearHead(in_features=32, num_classes=5)
    out_l = linear(feats)
    assert out_l.shape == (10, 5)

    # Cosine
    cosine = CosineHead(in_features=32, num_classes=5)
    out_c = cosine(feats)
    assert out_c.shape == (10, 5)

    # NCM
    ncm = NCMHead(in_features=32, num_classes=5)
    ncm.update_means(feats, labels)
    out_n = ncm(feats)
    assert out_n.shape == (10, 5)
