"""
Baseline 7: ASTGCN (simplified)
Attention-Based Spatial-Temporal Graph Convolutional Networks.
Guo et al., AAAI 2019.
Adds spatial and temporal attention on top of STGCN.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttention(nn.Module):
    def __init__(self, n_nodes: int, t_in: int, channels: int) -> None:
        super().__init__()
        self.W1 = nn.Linear(t_in, 1)
        self.W2 = nn.Linear(channels, t_in)
        self.W3 = nn.Linear(channels, 1)
        self.Vs = nn.Linear(n_nodes, n_nodes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, N, T, C] → attention [B, N, N]"""
        lhs = self.W1(x.permute(0, 1, 3, 2)).squeeze(-1)   # [B, N, C]
        rhs = self.W2(x).permute(0, 2, 1, 3)               # [B, T, N, C]
        rhs = self.W3(rhs).squeeze(-1)                      # [B, T, N]
        product = torch.bmm(lhs, rhs.mean(dim=1))           # [B, N, N]
        return F.softmax(self.Vs(torch.sigmoid(product)), dim=-1)


class TemporalAttention(nn.Module):
    def __init__(self, n_nodes: int, t_in: int, channels: int) -> None:
        super().__init__()
        self.U1 = nn.Linear(n_nodes, 1)
        self.U2 = nn.Linear(channels, n_nodes)
        self.U3 = nn.Linear(channels, 1)
        self.Ve = nn.Linear(t_in, t_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, N, T, C] → attention [B, T, T]"""
        lhs = self.U1(x.permute(0, 2, 3, 1)).squeeze(-1)   # [B, T, C]
        rhs = self.U2(x.permute(0, 2, 1, 3))               # [B, T, N, C]
        rhs = self.U3(rhs).squeeze(-1)                      # [B, T, N]
        product = torch.bmm(lhs, rhs.permute(0, 2, 1))     # [B, T, T]
        return F.softmax(self.Ve(torch.sigmoid(product)), dim=-1)


class ASTGCNBlock(nn.Module):
    def __init__(self, n_nodes: int, t_in: int, channels: int = 64) -> None:
        super().__init__()
        self.spatial_attn  = SpatialAttention(n_nodes, t_in, channels)
        self.temporal_attn = TemporalAttention(n_nodes, t_in, channels)

        self.gcn  = nn.Linear(channels, channels)
        self.tcn  = nn.Conv2d(channels, channels, kernel_size=(1, 3), padding=(0, 1))
        self.bn   = nn.BatchNorm2d(channels)
        self.proj = nn.Linear(1, channels)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """x: [B, N, T, C_in] (first block: C_in=1)"""
        B, N, T, C = x.shape
        if C == 1:
            x = self.proj(x)
            C = x.shape[-1]

        # Spatial attention
        S = self.spatial_attn(x)               # [B, N, N]
        x_s = torch.bmm(S, x.reshape(B, N, T * C)).reshape(B, N, T, C)

        # Temporal attention
        E = self.temporal_attn(x)              # [B, T, T]
        x_t = torch.bmm(x_s.reshape(B * N, T, C), E.unsqueeze(1).expand(B, N, T, T).reshape(B * N, T, T))
        x_t = x_t.reshape(B, N, T, C)

        # GCN
        A_hat = adj + torch.eye(N, device=adj.device)
        d_inv = 1.0 / (A_hat.sum(-1, keepdim=True) + 1e-8)
        A_norm = A_hat * d_inv
        x_gcn = torch.bmm(A_norm.unsqueeze(0).expand(B, -1, -1), x_t.reshape(B, N, T * C))
        x_gcn = self.gcn(x_gcn.reshape(B * N, T, C)).reshape(B, N, T, C)

        # TCN
        x_out = x_gcn.permute(0, 3, 1, 2)     # [B, C, N, T]
        x_out = F.relu(self.tcn(x_out))
        x_out = self.bn(x_out)
        return x_out.permute(0, 2, 3, 1)       # [B, N, T, C]


class ASTGCNBaseline(nn.Module):
    def __init__(self, n_zones: int = 263, t_in: int = 12, h_pred: int = 3, channels: int = 64) -> None:
        super().__init__()
        self.block1 = ASTGCNBlock(n_zones, t_in, channels)
        self.block2 = ASTGCNBlock(n_zones, t_in, channels)
        self.out    = nn.Linear(channels * t_in, h_pred)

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

        x = demand_in.unsqueeze(-1)             # [B, N, T, 1]
        x = self.block1(x, adj)                 # [B, N, T, C]
        x = self.block2(x, adj)
        B, Nn, Tt, C = x.shape
        x = x.reshape(B, Nn, Tt * C)
        return self.out(x)                      # [B, N, H_pred]
