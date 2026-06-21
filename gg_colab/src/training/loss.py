"""
Training loss: Huber loss + spatial smoothness regularizer.
The smoothness term penalizes large differences between predictions
of geographically adjacent zones, encouraging spatial coherence.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CASTNetLoss(nn.Module):
    def __init__(self, delta: float = 1.0, spatial_reg_weight: float = 0.1) -> None:
        super().__init__()
        self.huber  = nn.HuberLoss(delta=delta, reduction="mean")
        self.lambda_s = spatial_reg_weight

    def spatial_smoothness(self, pred: torch.Tensor, adj: torch.Tensor | None) -> torch.Tensor:
        """
        pred: [B, N, H_pred]
        adj:  [N, N] adjacency (normalized)
        Penalizes ||ŷ_i - ŷ_j||^2 for connected zones.
        """
        if adj is None or self.lambda_s == 0:
            return torch.tensor(0.0, device=pred.device)

        B, N, H = pred.shape
        p = pred.mean(dim=-1)   # [B, N] average over horizon
        # Laplacian-based smoothness: tr(p^T L p) = sum_ij A_ij (p_i - p_j)^2 / 2
        adj_b = adj.unsqueeze(0).expand(B, -1, -1)   # [B, N, N]
        p_i = p.unsqueeze(2).expand(-1, -1, N)       # [B, N, N]
        p_j = p.unsqueeze(1).expand(-1, N, -1)       # [B, N, N]
        diff_sq = adj_b * (p_i - p_j) ** 2
        return diff_sq.sum() / (2 * B * N)

    def forward(
        self,
        pred:   torch.Tensor,
        target: torch.Tensor,
        adj:    torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        pred, target: [B, N, H_pred]
        returns: total_loss, dict of loss components
        """
        h_loss = self.huber(pred, target)
        s_loss = self.spatial_smoothness(pred, adj)
        total  = h_loss + self.lambda_s * s_loss
        return total, {"huber": h_loss.item(), "spatial_reg": s_loss.item()}
