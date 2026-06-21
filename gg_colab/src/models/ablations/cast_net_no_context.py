"""
Ablation: CAST-Net without context branch.
GCR uses a learnable bias vector instead of context encoding.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..cast_net.temporal_encoder import TemporalEncoder
from ..cast_net.spatial_encoder  import SpatialEncoder
from ..cast_net.stim             import STIM
from ..cast_net.prediction_head  import PredictionHead


class CASTNetNoContext(nn.Module):
    def __init__(self, hidden_dim: int = 128, t_in: int = 12, h_pred: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.temporal_encoder = TemporalEncoder(t_in=t_in, hidden_dim=hidden_dim, dropout=dropout)
        self.spatial_encoder  = SpatialEncoder(t_in=t_in, hidden_dim=hidden_dim, dropout=dropout)
        self.stim = STIM(hidden_dim, dropout=dropout)
        self.head = PredictionHead(hidden_dim * 2, h_pred)
        # Fixed learnable routing bias (not conditioned on context)
        self.alpha_bias = nn.Parameter(torch.zeros(3))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, demand_in, context=None, edge_index=None, edge_weight=None, adj=None):
        f_temporal = self.temporal_encoder(demand_in)
        f_spatial  = self.spatial_encoder(demand_in, edge_index, edge_weight, adj)
        alpha = F.softmax(self.alpha_bias, dim=0)
        interaction = f_spatial * f_temporal
        f_fused = self.norm(alpha[0] * f_spatial + alpha[1] * f_temporal + alpha[2] * interaction)
        enriched = self.stim(f_spatial, f_temporal, f_fused)
        return self.head(enriched)
