"""
Branch 3: Context Encoder (CE)
Encodes weather, cyclic time, and event features into a 128-d context vector c.
c is consumed by the Gated Context Router (GCR) to compute routing weights α.
"""
import torch
import torch.nn as nn


class ContextEncoder(nn.Module):
    def __init__(
        self,
        weather_dim: int = 5,
        time_dim: int = 6,
        event_dim: int = 1,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.weather_dim = weather_dim
        self.time_dim    = time_dim
        self.event_dim   = event_dim
        context_dim = weather_dim + time_dim + event_dim   # 12

        # Weather sub-network
        self.weather_net = nn.Sequential(
            nn.Linear(weather_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 64),
            nn.ReLU(),
        )

        # Time sub-network (cyclic features already encode periodicity)
        self.time_net = nn.Sequential(
            nn.Linear(time_dim, 32),
            nn.ReLU(),
        )

        # Event sub-network
        self.event_net = nn.Sequential(
            nn.Linear(event_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
        )

        # Fusion projection → hidden_dim
        fused_dim = 64 + 32 + 32   # 128
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """
        context: [B, 12]  (weather(5) + time(6) + event(1))
        returns: c ∈ [B, hidden_dim]
        """
        w = context[:, :self.weather_dim]
        t = context[:, self.weather_dim : self.weather_dim + self.time_dim]
        e = context[:, self.weather_dim + self.time_dim :]

        w_feat = self.weather_net(w)   # [B, 64]
        t_feat = self.time_net(t)      # [B, 32]
        e_feat = self.event_net(e)     # [B, 32]

        fused = torch.cat([w_feat, t_feat, e_feat], dim=-1)   # [B, 128]
        return self.fusion(fused)                              # [B, 128]
