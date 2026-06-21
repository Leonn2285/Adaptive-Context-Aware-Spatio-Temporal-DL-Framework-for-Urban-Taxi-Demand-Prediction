"""
Spatio-Temporal Interaction Module (STIM).

Cross-attention where temporal features query spatial features,
followed by concatenation with GCR output and a GRU smoothing step.
Captures higher-order spatio-temporal correlations beyond the GCR fusion.
"""
import torch
import torch.nn as nn


class STIM(nn.Module):
    def __init__(self, hidden_dim: int = 128, n_heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        # Cross-attention: Q from temporal, K/V from spatial
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.attn_norm = nn.LayerNorm(hidden_dim)

        # Concatenate cross-attention output with GCR fused output → 2*hidden_dim
        # then project back to 2*hidden_dim for GRU
        self.pre_gru_proj = nn.Linear(hidden_dim * 2, hidden_dim * 2)

        # GRU smoothing over nodes (treats N as sequence length)
        self.gru = nn.GRU(
            input_size=hidden_dim * 2,
            hidden_size=hidden_dim * 2,
            num_layers=1,
            batch_first=True,
        )
        self.out_norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout  = nn.Dropout(dropout)

    def forward(
        self,
        f_spatial:  torch.Tensor,   # [B, N, hidden_dim]
        f_temporal: torch.Tensor,   # [B, N, hidden_dim]
        f_gcr:      torch.Tensor,   # [B, N, hidden_dim]  GCR fused output
    ) -> torch.Tensor:
        """Returns enriched representation [B, N, 2*hidden_dim]."""
        # Cross-attention: temporal queries attend to spatial keys/values
        attn_out, _ = self.cross_attn(f_temporal, f_spatial, f_spatial)
        attn_out = self.attn_norm(f_temporal + self.dropout(attn_out))   # [B, N, D]

        # Concat attended features with GCR output
        combined = torch.cat([attn_out, f_gcr], dim=-1)   # [B, N, 2D]
        combined = self.pre_gru_proj(combined)             # [B, N, 2D]

        # GRU over node dimension (N as sequence)
        gru_out, _ = self.gru(combined)                   # [B, N, 2D]
        return self.out_norm(gru_out)                      # [B, N, 2*hidden_dim]
