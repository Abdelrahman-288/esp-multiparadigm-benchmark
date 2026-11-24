"""Patch-Transformer for Representation C (5 Harmonic Spectral Patches).

Aligned with TEML tokenization of physical order harmonics.
"""
from typing import Optional
import torch
import torch.nn as nn

from src.continual.models.heads import LinearHead, CosineHead, NCMHead


class PatchTransformer(nn.Module):
    """Compact Transformer processing 5 tokenized harmonic frequency patches."""

    def __init__(
        self,
        num_patches: int = 5,
        patch_dim: int = 128,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        latent_dim: int = 64,
        num_classes: int = 5,
        dropout: float = 0.1,
        head_type: str = "linear"
    ):
        super().__init__()
        self.num_patches = num_patches
        self.patch_dim = patch_dim
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim
        self.head_type = head_type

        # Linear projection of each frequency patch to token embedding
        self.patch_embed = nn.Linear(patch_dim, embed_dim)

        # Learnable classification token ([CLS]) and position embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="relu",
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.latent_proj = nn.Sequential(
            nn.Linear(embed_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU(inplace=True)
        )

        if head_type == "linear":
            self.head = LinearHead(latent_dim, num_classes)
        elif head_type == "cosine":
            self.head = CosineHead(latent_dim, num_classes)
        elif head_type == "ncm":
            self.head = NCMHead(latent_dim, num_classes)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (B, num_patches, patch_dim)
        b = x.shape[0]
        tokens = self.patch_embed(x)  # (B, num_patches, embed_dim)

        cls_tokens = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat((cls_tokens, tokens), dim=1)  # (B, num_patches + 1, embed_dim)
        tokens = tokens + self.pos_embed
        tokens = self.dropout(tokens)

        encoded = self.transformer_encoder(tokens)
        cls_out = encoded[:, 0]  # Take [CLS] token representation
        return self.latent_proj(cls_out)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        logits = self.head(features)
        if return_features:
            return logits, features
        return logits
