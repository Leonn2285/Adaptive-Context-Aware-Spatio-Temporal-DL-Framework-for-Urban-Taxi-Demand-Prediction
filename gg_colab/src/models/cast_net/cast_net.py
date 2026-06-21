"""
CAST-Net: Context-Adaptive Spatio-Temporal Network
Main model class assembling all six modules.

Forward signature:
    demand_in   [B, N, T_in]
    context     [B, 12]
    edge_index  [2, E]   (optional, PyG format)
    edge_weight [E]      (optional)
    adj         [N, N]   (optional dense, used when PyG unavailable)
    → predictions [B, N, H_pred]
"""
import torch
import torch.nn as nn

from .context_encoder  import ContextEncoder
from .temporal_encoder import TemporalEncoder
from .spatial_encoder  import SpatialEncoder
from .gated_router     import GatedContextRouter
from .stim             import STIM
from .prediction_head  import PredictionHead


class CASTNet(nn.Module):
    def __init__(
        self,
        n_zones:     int   = 263,
        t_in:        int   = 12,
        h_pred:      int   = 3,
        hidden_dim:  int   = 128,
        n_gcn_layers: int  = 3,
        dilations:   list  | None = None,
        n_heads:     int   = 8,
        stim_heads:  int   = 4,
        context_dim: int   = 12,
        weather_dim: int   = 5,
        time_dim:    int   = 6,
        event_dim:   int   = 1,
        dropout:     float = 0.2,
    ) -> None:
        super().__init__()
        if dilations is None:
            dilations = [1, 2, 4, 8]

        self.n_zones    = n_zones
        self.t_in       = t_in
        self.h_pred     = h_pred
        self.hidden_dim = hidden_dim

        # Three input branches
        self.context_encoder  = ContextEncoder(weather_dim, time_dim, event_dim, hidden_dim, dropout)
        self.temporal_encoder = TemporalEncoder(t_in, in_dim=1, hidden_dim=hidden_dim, dilations=dilations, n_heads=n_heads, dropout=dropout)
        self.spatial_encoder  = SpatialEncoder(t_in, in_dim=1, hidden_dim=hidden_dim, n_layers=n_gcn_layers, dropout=dropout)

        # Fusion + interaction
        self.gcr  = GatedContextRouter(hidden_dim, dropout=0.1)
        self.stim = STIM(hidden_dim, stim_heads, dropout)

        # Prediction
        self.head = PredictionHead(in_dim=hidden_dim * 2, h_pred=h_pred, dropout=dropout * 0.5)

    def forward(
        self,
        demand_in:   torch.Tensor,
        context:     torch.Tensor,
        edge_index:  torch.Tensor | None = None,
        edge_weight: torch.Tensor | None = None,
        adj:         torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        demand_in:   [B, N, T_in]
        context:     [B, 12]
        returns:     [B, N, H_pred]
        """
        # Branch outputs: all [B, N, hidden_dim]
        c          = self.context_encoder(context)                                     # [B, hidden_dim]
        f_temporal = self.temporal_encoder(demand_in)                                  # [B, N, hidden_dim]
        f_spatial  = self.spatial_encoder(demand_in, edge_index, edge_weight, adj)     # [B, N, hidden_dim]

        # Adaptive fusion via GCR
        f_gcr = self.gcr(f_spatial, f_temporal, c)                                    # [B, N, hidden_dim]

        # Spatio-temporal interaction
        enriched = self.stim(f_spatial, f_temporal, f_gcr)                            # [B, N, 2*hidden_dim]

        # Prediction
        return self.head(enriched)                                                     # [B, N, H_pred]

    @property
    def last_routing_weights(self) -> torch.Tensor | None:
        """Returns α₁,α₂,α₃ from the last forward pass. Used in GCR analysis."""
        return self.gcr.last_alpha

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = CASTNet()
    print(f"CAST-Net parameters: {model.count_parameters():,}")

    B, N, T = 4, 263, 12
    demand  = torch.randn(B, N, T)
    context = torch.randn(B, 12)
    out     = model(demand, context)
    print(f"Output shape: {out.shape}")   # expected [4, 263, 3]
    print(f"Routing weights: {model.last_routing_weights}")
