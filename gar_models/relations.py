"""R01: identity-aligned pair geometry before pooling; no upstream changes."""
from __future__ import annotations

import torch
from torch import nn


def pair_geometry(features, observed):
    """B,T,N,8 -> B,T,N*N,23 and valid ordered ball/player/opponent pairs.

    Input uses the unchanged reference scales: x/85, y/50, displacement/110,
    height/30. Recompute same-identity displacement; never bridge a missing frame.
    ESTIMATED and VISIBLE are both available, without adding source-status flags.
    Horizontal distance and ball height remain separate quantities.
    """
    if features.ndim != 4 or features.shape[-1] != 8:
        raise ValueError('Expected identity-aligned B,T,N,8 features')
    if observed.shape != features.shape[:3] or observed.dtype != torch.bool:
        raise ValueError('Expected Boolean availability mask')
    clean = torch.where(observed[..., None], features, 0)
    if not torch.isfinite(clean).all():
        raise ValueError('Nonfinite available features; do not silently impute')
    roles = clean[..., 2:5]
    if not torch.equal(roles.sum(-1), observed.to(features.dtype)) or not ((roles == 0) | (roles == 1)).all():
        raise ValueError('Expected canonical entity role flags')
    moving = torch.zeros_like(observed)
    moving[:, 1:] = observed[:, 1:] & observed[:, :-1]
    scale = features.new_tensor([85 / 110, 50 / 110])
    delta = torch.zeros_like(clean[..., :2])
    delta[:, 1:] = torch.where(moving[:, 1:, :, None],
        (clean[:, 1:, :, :2] - clean[:, :-1, :, :2]) * scale, 0)
    clean = torch.cat((clean[..., :5], delta, clean[..., 7:8]), -1)
    b, t, n, _ = clean.shape
    left = clean[:, :, :, None, :].expand(b, t, n, n, 8)
    right = clean[:, :, None, :, :].expand(b, t, n, n, 8)
    ball_player = (left[..., 2] == 1) & (right[..., 3:5].sum(-1) == 1)
    opponents = ((left[..., 3] == 1) & (right[..., 4] == 1)) | ((left[..., 4] == 1) & (right[..., 3] == 1))
    valid = (observed[:, :, :, None] & observed[:, :, None, :]) & (ball_player | opponents)
    relative = right[..., :2] - left[..., :2]
    horizontal_distance = torch.linalg.vector_norm(relative * scale, dim=-1, keepdim=True)
    relative_delta = right[..., 5:7] - left[..., 5:7]
    first_move = moving[:, :, :, None, None].expand(b, t, n, n, 1)
    second_move = moving[:, :, None, :, None].expand(b, t, n, n, 1)
    geometry = torch.cat((left, right, relative, horizontal_distance, relative_delta,
                          first_move.to(features.dtype), second_move.to(features.dtype)), -1)
    geometry = torch.where(valid[..., None], geometry, 0)
    return geometry.reshape(b, t, n*n, 23), valid.reshape(b, t, n*n)


class RelationBranch(nn.Module):
    """Same geometry and pooling; time exchange is the controlled difference."""
    def __init__(self, mode):
        super().__init__()
        if mode not in ('pointwise', 'temporal'):
            raise ValueError('Unknown relation mode')
        self.mode = mode
        self.pair_encoder = nn.Sequential(nn.Linear(23, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
        # 6208 temporal versus 6207 pointwise parameters; shared modules are
        # created first, preserving their initialization for matched seeds.
        self.projection = nn.Linear(32, 64)
        kernel, hidden = (3, 32) if mode == 'temporal' else (1, 95)
        self.first = nn.Conv1d(32, hidden, kernel, padding=kernel//2)
        self.second = nn.Conv1d(hidden, 32, kernel, padding=kernel//2)
        self.activation = nn.GELU()

    def encode_pairs(self, geometry, valid):
        clean = torch.where(valid[..., None], geometry, 0)
        b, t, p, _ = clean.shape
        encoded = self.pair_encoder(clean)
        mask = valid.permute(0, 2, 1).reshape(b*p, 1, t)
        x = encoded.permute(0, 2, 3, 1).reshape(b*p, 32, t)
        x = torch.where(mask, self.activation(self.first(torch.where(mask, x, 0))), 0)
        x = torch.where(mask, self.activation(self.second(x)), 0)
        return x.reshape(b, p, 32, t).permute(0, 3, 1, 2)

    def forward(self, features, observed):
        geometry, valid = pair_geometry(features, observed)
        encoded = self.encode_pairs(geometry, valid)
        pooled = encoded.masked_fill(~valid[..., None], -torch.inf).amax(dim=(1, 2))
        available = valid.any(dim=(1, 2))[:, None]
        pooled = torch.where(available, pooled, 0)
        return torch.where(available, self.projection(pooled), 0)


class TrackingWithRelations(nn.Module):
    """Unchanged reference context plus the controlled relation branch."""
    def __init__(self, reference, mode):
        super().__init__()
        self.context_backbone = reference.backbone
        self.context_neck = reference.neck
        if int(reference.neck.feat_dim) != 64:
            raise ValueError('Expected canonical 64-dimensional context')
        # Allocate identical common modules before the variant-specific layers.
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(),
                                  nn.Dropout(.1), nn.Linear(64, 10))
        self.relations = RelationBranch(mode)
        self.mode = mode

    def forward(self, batch):
        b, t = int(batch['batch_size']), int(batch['seq_len'])
        features = batch['x']
        if t != 16 or features.shape != (b*t*23, 8):
            raise ValueError('Expected canonical sixteen-frame reference layout')
        context = self.context_backbone(features, batch['edge_index'], batch['batch'])
        context = self.context_neck(context.reshape(b, t, -1))
        dense = batch.get('trajectory_x')
        if dense is None:
            dense = features.reshape(b, t, 23, 8)
        observed = (dense[..., 2:5] == 1).any(-1)
        return self.head(torch.cat((context, self.relations(dense, observed)), -1))
