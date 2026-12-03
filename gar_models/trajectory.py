"""A masked per-entity trajectory branch and its pointwise capacity control."""
from __future__ import annotations

import torch
from torch import nn


def align_trajectory_features(features: torch.Tensor, indices: torch.Tensor,
                              pitch_half_length: float = 85., pitch_half_width: float = 50.,
                              max_displacement: float = 110.) -> torch.Tensor:
    """Gather normalized features by identity; recompute same-player deltas.

    indices are routing metadata only. No identity value enters a feature.
    The graph features supplied to the context branch are not modified.
    """
    if features.ndim!=3 or features.shape[1:]!=(23,8) or indices.shape[0]!=features.shape[0]:
        raise ValueError('Expected T×23×8 features and T×N routing indices')
    if indices.dtype!=torch.long or indices.min() < -1 or indices.max() > 22:
        raise ValueError('Invalid trajectory routing indices')
    gathered=features.gather(1,indices.clamp_min(0)[...,None].expand(-1,-1,8))
    gathered=torch.where((indices>=0)[...,None],gathered,0)
    observed=(gathered[...,2:5]==1).any(dim=-1) & (indices>=0)
    delta=torch.zeros_like(gathered[...,:2])
    scale=features.new_tensor([pitch_half_length/max_displacement,pitch_half_width/max_displacement])
    delta[1:]=torch.where((observed[1:] & observed[:-1])[...,None],
                          (gathered[1:,:,:2]-gathered[:-1,:,:2])*scale,0)
    return torch.cat((gathered[...,:5],delta,gathered[...,7:8]),dim=-1)


class TrajectoryBranch(nn.Module):
    def __init__(self, mode: str, input_dim: int = 8, output_dim: int = 64):
        super().__init__()
        if mode not in {"temporal", "pointwise"}:
            raise ValueError("Mode must be temporal or pointwise")
        # Match the pointwise parameter budget to the two kernel-3 layers.
        target = 3*input_dim*output_dim + output_dim + 3*output_dim**2 + output_dim
        hidden = output_dim if mode == "temporal" else round((target-output_dim)/(input_dim+output_dim+1))
        kernel = 3 if mode == "temporal" else 1
        self.input_dim, self.output_dim, self.mode = input_dim, output_dim, mode
        self.first = nn.Conv1d(input_dim, hidden, kernel, padding=kernel//2)
        self.second = nn.Conv1d(hidden, output_dim, kernel, padding=kernel//2)
        self.activation = nn.GELU()

    def encode(self, features: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        """Return B×T×N×H features, with zero values at unobserved slots."""
        if features.ndim != 4 or observed.shape != features.shape[:3]:
            raise ValueError("Expected B×T×N×F features and B×T×N mask")
        if observed.dtype != torch.bool or features.shape[-1] != self.input_dim:
            raise ValueError("Invalid mask dtype or feature dimension")
        batch, frames, nodes, _ = features.shape
        # where, rather than multiplication, also removes NaN/Inf padding.
        clean = torch.where(observed[..., None], features, 0)
        x = clean.permute(0, 2, 3, 1).reshape(batch*nodes, self.input_dim, frames)
        mask = observed.permute(0, 2, 1).reshape(batch*nodes, 1, frames)
        x = torch.where(mask, self.activation(self.first(x)), 0)
        x = torch.where(mask, self.activation(self.second(x)), 0)
        return x.reshape(batch, nodes, self.output_dim, frames).permute(0, 3, 1, 2)

    def forward(self, features: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(features, observed)
        pooled = encoded.masked_fill(~observed[..., None], -torch.inf).amax(dim=(1, 2))
        any_observed = observed.any(dim=(1, 2))[:, None]
        return torch.where(any_observed, pooled, 0)


class TrackingWithTrajectory(nn.Module):
    """Keep the reference context encoder; fuse a separately masked branch.

    This is an explicit project model, not an OpenSportsLib factory override.
    Loading requires this constructor and a strictly matching state_dict.
    """
    def __init__(self, reference: nn.Module, mode: str, num_classes: int = 10):
        super().__init__()
        self.context_backbone = reference.backbone
        self.context_neck = reference.neck
        hidden = int(reference.neck.feat_dim)
        # Create the fusion head before the differing branches so its initial
        # weights can match when both models start with the same RNG seed.
        self.head = nn.Sequential(nn.Linear(2*hidden, hidden), nn.ReLU(),
                                  nn.Dropout(.1), nn.Linear(hidden, num_classes))
        self.trajectory = TrajectoryBranch(mode, output_dim=hidden)
        self.mode = mode

    def forward(self, batch: dict) -> torch.Tensor:
        batch_size, frames = int(batch['batch_size']), int(batch['seq_len'])
        features = batch['x']
        if features.shape != (batch_size*frames*23, 8):
            raise ValueError("Prototype expects the canonical 23-node/8-feature layout")
        context = self.context_backbone(features, batch['edge_index'], batch['batch'])
        context = self.context_neck(context.reshape(batch_size, frames, -1))
        dense = batch.get('trajectory_x')
        if dense is None:
            dense = features.reshape(batch_size, frames, 23, 8)
        # Entity one-hot flags remain 1 for observed objects after all three
        # reference augmentations. Missing flags are never 1.
        observed = (dense[..., 2:5] == 1).any(dim=-1)
        trajectory = self.trajectory(dense, observed)
        return self.head(torch.cat((context, trajectory), dim=-1))
