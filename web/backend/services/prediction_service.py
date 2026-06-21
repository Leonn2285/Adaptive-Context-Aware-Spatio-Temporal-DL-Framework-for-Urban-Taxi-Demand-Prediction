"""
Prediction service: loads CAST-Net model, manages graph tensors,
and serves demand predictions with LRU cache.
"""
import sys
import json
import numpy as np
import torch
import pandas as pd
from functools import lru_cache
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.models.cast_net.cast_net import CASTNet
from src.utils.config import DATA_DIR, CHECKPOINT_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


class PredictionService:
    INTERVAL_MIN = 15
    T_IN = 12

    def __init__(self) -> None:
        self.device = torch.device(
            "mps"  if torch.backends.mps.is_available() else
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        processed = DATA_DIR / "processed"

        # Load demand matrix and normalization stats
        self.demand    = np.load(processed / "demand_matrix.npy")        # [T, N]
        self.context   = np.load(processed / "context_features.npy")     # [T, 12]
        self.mean      = np.load(processed / "demand_mean.npy")          # [1, N]
        self.std       = np.load(processed / "demand_std.npy")           # [1, N]
        self.demand_norm = (self.demand - self.mean) / self.std

        ts_df          = pd.read_csv(processed / "timestamps.csv")
        self.timestamps = pd.DatetimeIndex(pd.to_datetime(ts_df["timestamp"]))
        self.ts_index   = {t: i for i, t in enumerate(self.timestamps)}

        # Load graph
        self.edge_index  = torch.from_numpy(np.load(processed / "edge_index.npy")).to(self.device)
        self.edge_weight = torch.from_numpy(np.load(processed / "edge_weight.npy")).to(self.device)
        self.adj         = torch.from_numpy(np.load(processed / "adjacency_normalized.npy")).to(self.device)

        # Load model
        self.model = CASTNet()
        ckpt = CHECKPOINT_DIR / "cast_net_default_best.pt"
        if ckpt.exists():
            self.model.load_state_dict(torch.load(ckpt, map_location=self.device))
            logger.info(f"Loaded CAST-Net from {ckpt}")
        else:
            logger.warning("No checkpoint found — using untrained model!")
        self.model.to(self.device).eval()

        self.n_zones = self.demand.shape[1]   # 263

    def _snap_to_slot(self, dt: datetime) -> pd.Timestamp:
        """Round datetime down to nearest 15-minute slot."""
        minute = (dt.minute // self.INTERVAL_MIN) * self.INTERVAL_MIN
        return pd.Timestamp(dt.replace(minute=minute, second=0, microsecond=0))

    @torch.no_grad()
    def predict_all_zones(self, dt: datetime) -> dict:
        """
        Returns predictions for all 263 zones at 3 future horizons.
        Uses LRU-style caching via a simple dict (timestamp → result).
        """
        slot   = self._snap_to_slot(dt)
        t_idx  = self.ts_index.get(slot)
        if t_idx is None or t_idx < self.T_IN:
            return {"error": f"Timestamp {slot} not in dataset range."}

        demand_in = torch.from_numpy(
            self.demand_norm[t_idx - self.T_IN : t_idx].T    # [N, T_in]
        ).unsqueeze(0).to(self.device)                         # [1, N, T_in]

        ctx = torch.from_numpy(
            self.context[t_idx].astype(np.float32)
        ).unsqueeze(0).to(self.device)                        # [1, 12]

        pred = self.model(demand_in, ctx, edge_index=self.edge_index, edge_weight=self.edge_weight)
        pred_np = pred.squeeze(0).cpu().numpy()                # [N, H_pred]

        # De-normalize
        pred_denorm = pred_np * self.std.squeeze(0) + self.mean.squeeze(0)  # [N, 3]

        routing = self.model.last_routing_weights
        alpha   = routing.squeeze(0).cpu().numpy().tolist() if routing is not None else [None, None, None]

        return {
            "datetime": slot.isoformat(),
            "predictions": pred_denorm.tolist(),   # [N, 3]
            "horizons_min": [15, 30, 45],
            "routing_weights": {"alpha1": alpha[0], "alpha2": alpha[1], "alpha3": alpha[2]},
        }

    def predict_zone(self, zone_id: int, dt: datetime) -> dict:
        result = self.predict_all_zones(dt)
        if "error" in result:
            return result
        zone_idx = zone_id - 1   # 1-indexed to 0-indexed
        if not (0 <= zone_idx < self.n_zones):
            return {"error": f"Invalid zone_id: {zone_id}"}
        return {
            "zone_id":  zone_id,
            "datetime": result["datetime"],
            "predictions": result["predictions"][zone_idx],
            "horizons_min": result["horizons_min"],
            "routing_weights": result["routing_weights"],
        }
