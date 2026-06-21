"""
Branch 2: Temporal Sequence Encoder (TSE)
Dilated causal Conv1D stack + Multi-head Self-Attention.
Captures multi-scale temporal patterns per zone independently.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """Causal (left-padded) dilated 1D convolution."""
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.padding = (kernel - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*N, C, T]
        x = F.pad(x, (self.padding, 0))
        return self.conv(x)


class DilatedTemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv = CausalConv1d(channels, channels, kernel=3, dilation=dilation)
        self.norm = nn.BatchNorm1d(channels)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.res_proj = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*N, C, T]
        out = self.drop(self.act(self.norm(self.conv(x))))
        return out + self.res_proj(x)


class TemporalEncoder(nn.Module):
    def __init__(
        self,
        t_in: int = 12,
        in_dim: int = 1,               # demand value per zone
        hidden_dim: int = 128,
        dilations: list[int] | None = None,
        n_heads: int = 8,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if dilations is None:
            dilations = [1, 2, 4, 8]
        self.t_in       = t_in
        self.hidden_dim = hidden_dim

        # Project input feature dim → hidden_dim
        self.input_proj = nn.Linear(in_dim, hidden_dim)

        # Learnable positional encoding
        self.pos_emb = nn.Embedding(t_in, hidden_dim)

        # Dilated causal conv stack
        self.conv_blocks = nn.ModuleList(
            [DilatedTemporalBlock(hidden_dim, d, dropout) for d in dilations]
        )

        # Multi-head self-attention with causal mask
        self.attn = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim)

        # Output projection to hidden_dim
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, demand_in: torch.Tensor) -> torch.Tensor:
        """
        demand_in: [B, N, T_in]
        returns:   [B, N, hidden_dim]
        """
        B, N, T = demand_in.shape
        assert T == self.t_in

        # Reshape to [B*N, T, 1] then project
        x = demand_in.reshape(B * N, T, 1)
        x = self.input_proj(x)                      # [B*N, T, hidden_dim]

        # Add positional encoding
        pos = torch.arange(T, device=x.device)
        x = x + self.pos_emb(pos).unsqueeze(0)      # [B*N, T, hidden_dim]

        # Dilated conv: reshape to [B*N, hidden_dim, T]
        x_conv = x.permute(0, 2, 1)
        for block in self.conv_blocks:
            x_conv = block(x_conv)
        x = x_conv.permute(0, 2, 1)                 # [B*N, T, hidden_dim]

        # Causal self-attention
        causal_mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        attn_out, _ = self.attn(x, x, x, attn_mask=causal_mask)
        x = self.attn_norm(x + self.dropout(attn_out))

        # Pool over time: take last step (most recent context)
        x = x[:, -1, :]                             # [B*N, hidden_dim]
        x = self.out_proj(x)

        return x.reshape(B, N, self.hidden_dim)      # [B, N, hidden_dim]
