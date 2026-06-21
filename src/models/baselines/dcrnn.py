"""
Baseline 5: DCRNN (simplified)
Diffusion Convolutional Recurrent Neural Network.
Li et al., ICLR 2018. Seq2seq with diffusion graph conv + GRU encoder-decoder.
Simplified version: single-step diffusion conv + stacked GRU.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionConv(nn.Module):
    """K-step random walk diffusion on graph."""
    def __init__(self, in_dim: int, out_dim: int, K: int = 3) -> None:
        super().__init__()
        self.K = K
        self.linear = nn.Linear((K + 1) * in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """x: [B, N, in_dim], adj: [N, N] row-normalized"""
        supports = [x]
        p = adj
        x_pow = x
        for _ in range(self.K):
            x_pow = torch.bmm(p.unsqueeze(0).expand(x.size(0), -1, -1), x_pow)
            supports.append(x_pow)
        return self.linear(torch.cat(supports, dim=-1))


class DCRNNLayer(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, K: int = 3) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.r_gate = DiffusionConv(in_dim + hidden_dim, hidden_dim, K)
        self.u_gate = DiffusionConv(in_dim + hidden_dim, hidden_dim, K)
        self.c_gate = DiffusionConv(in_dim + hidden_dim, hidden_dim, K)
        self.proj_x = nn.Linear(in_dim, hidden_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """x: [B, N, in_dim], h: [B, N, hidden_dim], adj: [N, N]"""
        x_proj = self.proj_x(x)
        xh = torch.cat([x, h], dim=-1)
        r = torch.sigmoid(self.r_gate(xh, adj))
        u = torch.sigmoid(self.u_gate(xh, adj))
        xrh = torch.cat([x, r * h], dim=-1)
        c = torch.tanh(self.c_gate(xrh, adj))
        return u * h + (1 - u) * c


class DCRNNBaseline(nn.Module):
    def __init__(
        self,
        t_in: int = 12,
        h_pred: int = 3,
        hidden_dim: int = 64,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.t_in    = t_in
        self.h_pred  = h_pred
        self.hidden_dim = hidden_dim

        # First layer takes raw demand (in_dim=1), subsequent layers take hidden_dim
        enc_dims = [1] + [hidden_dim] * (n_layers - 1)
        dec_dims = [1] + [hidden_dim] * (n_layers - 1)   # decoder also starts from raw demand
        self.encoder_layers = nn.ModuleList([DCRNNLayer(d, hidden_dim) for d in enc_dims])
        self.decoder_layers = nn.ModuleList([DCRNNLayer(d, hidden_dim) for d in dec_dims])
        self.out_proj = nn.Linear(hidden_dim, h_pred)

    def forward(
        self,
        demand_in: torch.Tensor,
        adj: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """demand_in: [B, N, T_in] → [B, N, H_pred]"""
        B, N, T = demand_in.shape
        if adj is None:
            adj = torch.eye(N, device=demand_in.device)

        # Encode
        h_list = [torch.zeros(B, N, self.hidden_dim, device=demand_in.device)
                  for _ in self.encoder_layers]

        for t in range(T):
            x_t = demand_in[:, :, t].unsqueeze(-1)   # [B, N, 1]
            for i, layer in enumerate(self.encoder_layers):
                h_list[i] = layer(x_t, h_list[i], adj)
                x_t = h_list[i]

        # Decode (single step → project to h_pred)
        h_dec = [h.clone() for h in h_list]
        x_dec = demand_in[:, :, -1].unsqueeze(-1)
        for i, layer in enumerate(self.decoder_layers):
            h_dec[i] = layer(x_dec, h_dec[i], adj)
            x_dec = h_dec[i]

        out = self.out_proj(h_dec[-1])   # [B, N, H_pred]
        return out
