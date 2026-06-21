"""
Baseline 6: STGCN (simplified)
Spatio-Temporal Graph Convolutional Networks.
Yu et al., IJCAI 2018. Pure convolutional, no RNN, no attention.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChebConv(nn.Module):
    """Chebyshev spectral graph convolution (K=3)."""
    def __init__(self, in_dim: int, out_dim: int, K: int = 3) -> None:
        super().__init__()
        self.K = K
        self.theta = nn.Parameter(torch.randn(K, in_dim, out_dim) * 0.01)

    def forward(self, x: torch.Tensor, L_hat: torch.Tensor) -> torch.Tensor:
        """x: [B, N, D], L_hat: [N, N] (normalized Laplacian, shifted to [-1,1])"""
        T0 = x
        T1 = torch.bmm(L_hat.unsqueeze(0).expand(x.size(0), -1, -1), x)
        out = (T0 @ self.theta[0]) + (T1 @ self.theta[1])
        T_prev, T_curr = T0, T1
        for k in range(2, self.K):
            T_next = 2 * torch.bmm(L_hat.unsqueeze(0).expand(x.size(0), -1, -1), T_curr) - T_prev
            out = out + T_next @ self.theta[k]
            T_prev, T_curr = T_curr, T_next
        return out


class STConvBlock(nn.Module):
    """Temporal Conv → Spatial GCN → Temporal Conv (sandwich structure)."""
    def __init__(self, channels: int, t_in: int) -> None:
        super().__init__()
        self.tcn1 = nn.Conv2d(1, channels, kernel_size=(1, 3), padding=(0, 1))
        self.gcn  = ChebConv(channels, channels)
        self.tcn2 = nn.Conv2d(channels, channels, kernel_size=(1, 3), padding=(0, 1))
        self.bn   = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor, L_hat: torch.Tensor) -> torch.Tensor:
        """x: [B, C_in, N, T]"""
        out = F.relu(self.tcn1(x.unsqueeze(1) if x.dim() == 3 else x))  # [B, C, N, T]
        B, C, N, T = out.shape
        # GCN: apply per timestep
        gcn_out = []
        for t in range(T):
            gcn_out.append(self.gcn(out[:, :, :, t].permute(0, 2, 1), L_hat))
        gcn_out = torch.stack(gcn_out, dim=-1)   # [B, N, C, T] → permute
        gcn_out = gcn_out.permute(0, 2, 1, 3)    # [B, C, N, T]
        out = F.relu(self.tcn2(gcn_out))
        return self.bn(out)


class STGCNBaseline(nn.Module):
    def __init__(self, t_in: int = 12, h_pred: int = 3, channels: int = 64) -> None:
        super().__init__()
        self.block1 = STConvBlock(channels, t_in)
        self.block2 = STConvBlock(channels, t_in)
        self.out_proj = nn.Linear(channels * t_in, h_pred)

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

        # Compute normalized Laplacian
        deg = adj.sum(dim=-1)
        D_inv_sqrt = torch.diag(1.0 / (deg.sqrt() + 1e-8))
        L = torch.eye(N, device=adj.device) - D_inv_sqrt @ adj @ D_inv_sqrt
        # Shift to [-1,1]: L_hat = 2L/lambda_max - I; approximate lambda_max=2
        L_hat = L - torch.eye(N, device=L.device)

        x = demand_in.unsqueeze(1)              # [B, 1, N, T]
        x = self.block1(x, L_hat)              # [B, C, N, T]
        x = self.block2(x, L_hat)              # [B, C, N, T]

        # Flatten C×T and project to H_pred
        B, C, Nn, Tt = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, Nn, C * Tt)
        return self.out_proj(x)                 # [B, N, H_pred]
