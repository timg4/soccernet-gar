"""G09 prototype: local ball/two-team GNN readout, then ordered time exchange.

Proximity weights are routing coefficients, never possession/contact labels.
No slot identity is matched across time. The original graph path is retained.
"""
import torch
from torch import nn
from torch_geometric.nn import GINConv, global_mean_pool


def local_duel_context(features, hidden):
    """B,T,23,8 and B,T,23,64 -> two directional B,T,196 contexts.

    Routing uses 1/(1+d_xy^2), distances in metres, independently per team.
    This fixed smooth 1m scale has no cut-off and is not a tackle threshold.
    Final four fields: expected ball-to-first/second-team distances /100m,
    expected first-to-second-team distance /100m, original ball height /30m.
    Weighted distances are expectations over actual positions, not new points.
    Both directions share the same later learned encoder/time filter.
    """
    if features.ndim != 4 or features.shape[-2:] != (23, 8):
        raise ValueError('Expected original B,T,23,8 features')
    if hidden.shape != (*features.shape[:3], 64):
        raise ValueError('Expected original 64-dimensional node embeddings')
    if not torch.isfinite(features).all() or not torch.isfinite(hidden).all():
        raise ValueError('Nonfinite original input or node embedding')
    roles = features[..., 2:5]
    canonical = ((roles == 0) | (roles == 1)).all(-1) & (roles.sum(-1) == 1)
    observed = canonical & (features[..., 0] != -2) & (features[..., 1] != -2)
    ball = observed & (roles[..., 0] == 1)
    home = observed & (roles[..., 1] == 1)
    away = observed & (roles[..., 2] == 1)
    if (ball.sum(-1) > 1).any():
        raise ValueError('Expected at most one source ball per graph')
    valid = ball.any(-1) & home.any(-1) & away.any(-1)
    xy = features[..., :2] * features.new_tensor([85., 50.])
    ball_xy = (xy * ball[..., None]).sum(-2)
    ball_h = (hidden * ball[..., None]).sum(-2)
    ball_z = (features[..., 7] * ball).sum(-1)
    distance = (xy - ball_xy[..., None, :]).norm(dim=-1)
    kernel = 1 / (1 + distance.square())

    def team(mask):
        weights = torch.where(mask, kernel, 0)
        # Adding one only to empty denominators preserves every nonempty sum.
        total = weights.sum(-1, keepdim=True)
        weights = weights / torch.where(total > 0, total, torch.ones_like(total))
        h = (hidden * weights[..., None]).sum(-2)
        d = (distance * weights).sum(-1) / 100
        return weights, h, d

    wh, hh, dh = team(home)
    wa, ha, da = team(away)
    pair_distance = (xy[..., :, None, :] - xy[..., None, :, :]).norm(dim=-1)
    # Symmetric weights keep the shared scalar bit-identical on team exchange,
    # including floating-point reduction order (same mathematical expectation).
    pair_weights = (wh[..., :, None] * wa[..., None, :] +
                    wa[..., :, None] * wh[..., None, :]) / 2
    pair_gap = (pair_distance * pair_weights).sum((-1, -2)) / 100
    forward = torch.cat((ball_h, hh, ha, torch.stack((dh, da, pair_gap, ball_z), -1)), -1)
    reverse = torch.cat((ball_h, ha, hh, torch.stack((da, dh, pair_gap, ball_z), -1)), -1)
    context = torch.stack((forward, reverse), dim=1)
    return torch.where(valid[:, None, :, None], context, 0), valid


class DuelResidual(nn.Module):
    """2272 parameters; zero final projection starts with no residual."""
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.encode = nn.Linear(196, 8, bias=False)
            self.time = nn.Conv1d(8, 8, 3, padding=1, bias=False)
            self.project = nn.Linear(8, 64, bias=False)
            nn.init.zeros_(self.project.weight)

    def forward(self, features, hidden):
        context, valid = local_duel_context(features, hidden)
        b, directions, t, _ = context.shape
        mask = valid[:, None, :, None]
        encoded = torch.where(mask, torch.nn.functional.gelu(self.encode(context)), 0)
        sequence = encoded.reshape(b * directions, t, 8).transpose(1, 2)
        sequence = self.time(sequence).transpose(1, 2).reshape(b, directions, t, 8)
        sequence = torch.where(mask, torch.nn.functional.gelu(sequence), 0)
        # Average after temporal processing: preserve each team's order through
        # time without choosing an attacking/defending side from a label.
        return self.project(sequence.mean(1)) * valid[..., None]


class DuelTracking(nn.Module):
    def __init__(self, base):
        super().__init__()
        layers = base.backbone.gcn_layers
        if base.backbone.conv_type != 'gin' or len(layers) != 20 or any(
            type(layer.conv) is not GINConv or layer.conv.aggr not in ('add', 'sum')
            for layer in layers
        ):
            raise ValueError('Expected pinned original 20-layer SUM GIN')
        self.base = base
        self.duel = DuelResidual()

    def forward(self, batch):
        b, t = int(batch['batch_size']), int(batch['seq_len'])
        x, assignment = batch['x'], batch['batch']
        if t != 16 or x.shape != (b * t * 23, 8):
            raise ValueError('Retain original 16 timepoints and 23 slots')
        expected = torch.arange(b * t, device=x.device).repeat_interleave(23)
        if assignment.dtype != torch.long or not torch.equal(assignment, expected):
            raise ValueError('Expected contiguous native per-frame graph assignment')
        h = self.base.backbone.node_encoder(x)
        for layer in self.base.backbone.gcn_layers:
            h = layer(h, batch['edge_index'])
        graph = global_mean_pool(h, assignment).view(b, t, 64)
        residual = self.duel(x.view(b, t, 23, 8), h.view(b, t, 23, 64))
        return self.base.head(self.base.neck(graph + residual))


def build_model(config, device, mode):
    """Control has no dormant parameters, wrapper or alternate forward."""
    from opensportslib.models.base.tracking import TrackingModel
    if mode not in ('original', 'duel'):
        raise ValueError('Unknown duel experiment mode')
    base = TrackingModel(config, device)
    return (base if mode == 'original' else DuelTracking(base)).to(device)
