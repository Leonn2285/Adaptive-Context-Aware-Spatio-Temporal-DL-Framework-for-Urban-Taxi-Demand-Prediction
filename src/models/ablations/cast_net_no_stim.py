"""
Ablation: CAST-Net without STIM (no cross-attention interaction).
GCR output is directly fed to prediction head after projection.
"""
import torch
import torch.nn as nn

from ..cast_net.context_encoder  import ContextEncoder
from ..cast_net.temporal_encoder import TemporalEncoder
from ..cast_net.spatial_encoder  import SpatialEncoder
from ..cast_net.gated_router     import GatedContextRouter
from ..cast_net.prediction_head  import PredictionHead


class CASTNetNoSTIM(nn.Module):
    def __init__(self, hidden_dim: int = 128, t_in: int = 12, h_pred: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.context_encoder  = ContextEncoder(hidden_dim=hidden_dim, dropout=dropout)
        self.temporal_encoder = TemporalEncoder(t_in=t_in, hidden_dim=hidden_dim, dropout=dropout)
        self.spatial_encoder  = SpatialEncoder(t_in=t_in, hidden_dim=hidden_dim, dropout=dropout)
        self.gcr  = GatedContextRouter(hidden_dim)
        self.proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.ReLU())
        self.head = PredictionHead(hidden_dim * 2, h_pred)

    def forward(self, demand_in, context, edge_index=None, edge_weight=None, adj=None):
        c          = self.context_encoder(context)
        f_temporal = self.temporal_encoder(demand_in)
        f_spatial  = self.spatial_encoder(demand_in, edge_index, edge_weight, adj)
        f_gcr      = self.gcr(f_spatial, f_temporal, c)
        enriched   = self.proj(f_gcr)                     # skip STIM
        return self.head(enriched)
