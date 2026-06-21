"""
Ablation: CAST-Net without GCR (static equal-weight fusion).
Replaces the Gated Context Router with a fixed average fusion.
"""
import torch
import torch.nn as nn

from ..cast_net.context_encoder  import ContextEncoder
from ..cast_net.temporal_encoder import TemporalEncoder
from ..cast_net.spatial_encoder  import SpatialEncoder
from ..cast_net.stim             import STIM
from ..cast_net.prediction_head  import PredictionHead


class CASTNetNoGCR(nn.Module):
    """Static α = [1/3, 1/3, 1/3] — no context-driven routing."""
    def __init__(self, hidden_dim: int = 128, t_in: int = 12, h_pred: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.context_encoder  = ContextEncoder(hidden_dim=hidden_dim, dropout=dropout)
        self.temporal_encoder = TemporalEncoder(t_in=t_in, hidden_dim=hidden_dim, dropout=dropout)
        self.spatial_encoder  = SpatialEncoder(t_in=t_in, hidden_dim=hidden_dim, dropout=dropout)
        self.stim = STIM(hidden_dim, dropout=dropout)
        self.head = PredictionHead(hidden_dim * 2, h_pred)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, demand_in, context, edge_index=None, edge_weight=None, adj=None):
        f_temporal = self.temporal_encoder(demand_in)
        f_spatial  = self.spatial_encoder(demand_in, edge_index, edge_weight, adj)
        # Static fusion — no routing
        f_fused = self.norm((f_spatial + f_temporal + f_spatial * f_temporal) / 3.0)
        enriched = self.stim(f_spatial, f_temporal, f_fused)
        return self.head(enriched)
