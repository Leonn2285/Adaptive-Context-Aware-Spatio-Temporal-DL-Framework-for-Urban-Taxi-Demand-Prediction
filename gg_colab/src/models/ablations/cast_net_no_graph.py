"""
Ablation: CAST-Net without graph spatial encoder.
Replaces the ST-GCN spatial branch with a per-zone MLP.
"""
import torch
import torch.nn as nn

from ..cast_net.context_encoder  import ContextEncoder
from ..cast_net.temporal_encoder import TemporalEncoder
from ..cast_net.gated_router     import GatedContextRouter
from ..cast_net.stim             import STIM
from ..cast_net.prediction_head  import PredictionHead


class ZoneMLP(nn.Module):
    """Per-zone MLP replacing graph convolution."""
    def __init__(self, t_in: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(t_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, demand_in: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.mlp(demand_in)   # [B, N, T_in] → [B, N, hidden_dim]


class CASTNetNoGraph(nn.Module):
    def __init__(self, hidden_dim: int = 128, t_in: int = 12, h_pred: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.context_encoder  = ContextEncoder(hidden_dim=hidden_dim, dropout=dropout)
        self.temporal_encoder = TemporalEncoder(t_in=t_in, hidden_dim=hidden_dim, dropout=dropout)
        self.spatial_encoder  = ZoneMLP(t_in, hidden_dim, dropout)   # no graph
        self.gcr  = GatedContextRouter(hidden_dim)
        self.stim = STIM(hidden_dim, dropout=dropout)
        self.head = PredictionHead(hidden_dim * 2, h_pred)

    def forward(self, demand_in, context, edge_index=None, edge_weight=None, adj=None):
        c          = self.context_encoder(context)
        f_temporal = self.temporal_encoder(demand_in)
        f_spatial  = self.spatial_encoder(demand_in)     # MLP, no graph
        f_gcr      = self.gcr(f_spatial, f_temporal, c)
        enriched   = self.stim(f_spatial, f_temporal, f_gcr)
        return self.head(enriched)
