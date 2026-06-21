"""
Gated Context Router (GCR) — core novelty of CAST-Net.

Given context vector c (from CE), computes soft routing weights α:
    α = softmax(W_α · c)     ∈ R^3

Then fuses the three branch outputs:
    F = α₁ · f_spatial + α₂ · f_temporal + α₃ · (f_spatial ⊙ f_temporal)

The interaction term (element-wise product) captures joint spatio-temporal
patterns that neither branch captures alone. α is conditioned on the current
context, so the model literally routes information differently on rainy days,
event nights, and rush hours — making it genuinely "adaptive".

Routing weights are logged during inference for the GCR analysis figure (Fig 4).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedContextRouter(nn.Module):
    def __init__(self, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        # Projects context vector to 3 scalar routing weights
        self.router = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )
        self.norm = nn.LayerNorm(hidden_dim)

        # Store last routing weights for analysis/logging
        self._last_alpha: torch.Tensor | None = None

    @property
    def last_alpha(self) -> torch.Tensor | None:
        return self._last_alpha

    def forward(
        self,
        f_spatial:  torch.Tensor,   # [B, N, hidden_dim]
        f_temporal: torch.Tensor,   # [B, N, hidden_dim]
        c:          torch.Tensor,   # [B, hidden_dim]
    ) -> torch.Tensor:
        """Returns fused representation [B, N, hidden_dim]."""
        # Compute routing weights from context
        alpha = F.softmax(self.router(c), dim=-1)    # [B, 3]
        self._last_alpha = alpha.detach()

        alpha1 = alpha[:, 0].unsqueeze(-1).unsqueeze(-1)   # [B, 1, 1]
        alpha2 = alpha[:, 1].unsqueeze(-1).unsqueeze(-1)
        alpha3 = alpha[:, 2].unsqueeze(-1).unsqueeze(-1)

        interaction = f_spatial * f_temporal                # element-wise [B, N, D]

        fused = alpha1 * f_spatial + alpha2 * f_temporal + alpha3 * interaction
        return self.norm(fused)   # [B, N, hidden_dim]
