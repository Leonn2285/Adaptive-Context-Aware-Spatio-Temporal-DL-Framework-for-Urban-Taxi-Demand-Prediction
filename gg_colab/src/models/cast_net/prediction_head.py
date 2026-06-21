"""
Prediction Head: MLP mapping [B, N, 2*hidden_dim] → [B, N, H_pred].
"""
import torch
import torch.nn as nn


class PredictionHead(nn.Module):
    def __init__(self, in_dim: int = 256, h_pred: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, h_pred),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, N, in_dim] → [B, N, H_pred]"""
        return self.mlp(x)
