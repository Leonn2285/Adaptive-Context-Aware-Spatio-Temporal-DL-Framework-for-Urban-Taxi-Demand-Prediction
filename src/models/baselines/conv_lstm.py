"""
Baseline 4: ConvLSTM
Treats demand as a 2D grid and applies convolutional LSTM.
Rasterizes 263 zones into a 20×14 grid (pad with zeros).
Reference: Shi et al., NeurIPS 2015.
"""
import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int, kernel: int = 3) -> None:
        super().__init__()
        pad = kernel // 2
        self.hidden_ch = hidden_ch
        self.gates = nn.Conv2d(in_ch + hidden_ch, 4 * hidden_ch, kernel, padding=pad)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat([x, h], dim=1)
        gates    = self.gates(combined)
        i, f, g, o = gates.chunk(4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTMBaseline(nn.Module):
    """
    Input: [B, T_in, N] zone demand series
    We rasterize to a simple sqrt(N) × sqrt(N) grid for spatial convolution.
    """
    GRID_H = 20
    GRID_W = 14   # 20×14 = 280 ≥ 263

    def __init__(self, t_in: int = 12, h_pred: int = 3, hidden_ch: int = 64, n_zones: int = 263) -> None:
        super().__init__()
        self.t_in    = t_in
        self.h_pred  = h_pred
        self.n_zones = n_zones
        self.grid_h  = self.GRID_H
        self.grid_w  = self.GRID_W

        self.cell1 = ConvLSTMCell(1, hidden_ch)
        self.cell2 = ConvLSTMCell(hidden_ch, hidden_ch)

        # Output: project hidden state at each future step
        self.head = nn.Conv2d(hidden_ch, h_pred, kernel_size=1)

    def _to_grid(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, N] → [B, T, 1, H, W]"""
        B, T, N = x.shape
        pad = self.grid_h * self.grid_w - N
        x_pad = torch.cat([x, torch.zeros(B, T, pad, device=x.device)], dim=-1)
        return x_pad.view(B, T, 1, self.grid_h, self.grid_w)

    def _from_grid(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, H_pred, H, W] → [B, N, H_pred]"""
        B, H, Hg, Wg = x.shape
        flat = x.view(B, H, -1)[:, :, : self.n_zones]   # [B, H_pred, N]
        return flat.permute(0, 2, 1)                      # [B, N, H_pred]

    def forward(self, demand_in: torch.Tensor, **kwargs) -> torch.Tensor:
        """demand_in: [B, N, T_in] → [B, N, H_pred]"""
        B, N, T = demand_in.shape
        x_grid = self._to_grid(demand_in.permute(0, 2, 1))   # [B, T, 1, H, W]

        h1 = torch.zeros(B, 64, self.grid_h, self.grid_w, device=demand_in.device)
        c1 = torch.zeros_like(h1)
        h2 = torch.zeros(B, 64, self.grid_h, self.grid_w, device=demand_in.device)
        c2 = torch.zeros_like(h2)

        for t in range(T):
            h1, c1 = self.cell1(x_grid[:, t], h1, c1)
            h2, c2 = self.cell2(h1, h2, c2)

        out = self.head(h2)   # [B, H_pred, H, W]
        return self._from_grid(out)
