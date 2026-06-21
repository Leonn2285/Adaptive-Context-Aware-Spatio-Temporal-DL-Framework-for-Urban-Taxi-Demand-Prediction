"""
Branch 1: Spatial-Graph Encoder (SGE)
3-layer Spatio-Temporal GCN using PyTorch Geometric.
Operates on the dual adjacency graph (A_dist + A_flow).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GCNConv
    _HAS_PYG = True
except ImportError:
    _HAS_PYG = False


class FallbackGraphConv(nn.Module):
    """Dense graph convolution fallback when PyG is not installed."""
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [B, N, in_dim], adj: [N, N] or [B, N, N]
        if adj.dim() == 2:
            adj = adj.unsqueeze(0).expand(x.size(0), -1, -1)
        agg = torch.bmm(adj, x)
        return self.linear(agg)


class STGCNLayer(nn.Module):
    """
    Single Spatio-Temporal GCN layer:
      1. Graph convolution over nodes
      2. Temporal convolution over T_in steps (1D conv)
      3. BatchNorm + ReLU + Dropout
    """
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        t_in: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.use_pyg = _HAS_PYG

        if self.use_pyg:
            self.gcn = GCNConv(in_dim, out_dim)
        else:
            self.gcn = FallbackGraphConv(in_dim, out_dim)

        # 1D temporal conv along T_in dimension
        self.tcn = nn.Conv1d(out_dim, out_dim, kernel_size=3, padding=1)
        self.bn  = nn.BatchNorm1d(out_dim)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

        # Residual if dims differ
        self.res = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_weight: torch.Tensor | None = None,
        adj: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x:           [B, N, T_in, in_dim]
        edge_index:  [2, E]  (PyG format)
        edge_weight: [E]
        adj:         [N, N]  (dense, fallback)
        returns:     [B, N, T_in, out_dim]
        """
        B, N, T, C = x.shape
        residual = self.res(x)

        # Graph conv: apply per time step
        x_flat = x.reshape(B * N * T, C)

        if self.use_pyg and edge_index is not None:
            # Replicate graph across batch×time
            out_list = []
            for b in range(B):
                for t in range(T):
                    node_feats = x[b, :, t, :]                         # [N, C]
                    node_out   = self.gcn(node_feats, edge_index, edge_weight)  # [N, out_dim]
                    out_list.append(node_out)
            x_gcn = torch.stack(out_list, dim=0).reshape(B, T, N, -1).permute(0, 2, 1, 3)
        else:
            assert adj is not None
            x_gcn = self.gcn(x.reshape(B * T, N, C), adj)
            x_gcn = x_gcn.reshape(B, T, N, -1).permute(0, 2, 1, 3)

        # Temporal conv: [B*N, out_dim, T]
        out_dim = x_gcn.shape[-1]
        x_tcn = x_gcn.reshape(B * N, T, out_dim).permute(0, 2, 1)    # [B*N, out, T]
        x_tcn = self.tcn(x_tcn).permute(0, 2, 1).reshape(B, N, T, out_dim)

        # Norm + activation
        x_out = x_tcn.reshape(B * N * T, out_dim)
        x_out = self.drop(self.act(self.bn(x_out)))
        x_out = x_out.reshape(B, N, T, out_dim)

        return x_out + residual


class SpatialEncoder(nn.Module):
    def __init__(
        self,
        t_in: int = 12,
        in_dim: int = 1,
        hidden_dim: int = 128,
        n_layers: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)

        dims = [hidden_dim] * (n_layers + 1)
        self.layers = nn.ModuleList([
            STGCNLayer(dims[i], dims[i + 1], t_in, dropout)
            for i in range(n_layers)
        ])

        # Temporal mean pooling + output projection
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        demand_in: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_weight: torch.Tensor | None = None,
        adj: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        demand_in: [B, N, T_in]
        returns:   [B, N, hidden_dim]
        """
        B, N, T = demand_in.shape
        x = demand_in.unsqueeze(-1)               # [B, N, T, 1]
        x = self.input_proj(x)                    # [B, N, T, hidden_dim]

        for layer in self.layers:
            x = layer(x, edge_index, edge_weight, adj)   # [B, N, T, hidden_dim]

        # Pool over time
        x = x.mean(dim=2)                         # [B, N, hidden_dim]
        return self.out_proj(x)
