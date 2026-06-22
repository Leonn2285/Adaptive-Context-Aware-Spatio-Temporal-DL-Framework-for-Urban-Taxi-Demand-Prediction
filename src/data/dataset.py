"""
PyTorch Dataset for CAST-Net sliding-window samples.

Each sample:
  demand_in  [N, T_in]   — normalized demand history
  context    [12]        — context vector at prediction time t
  demand_out [N, H_pred] — normalized demand targets (t+1 … t+H_pred)
  t_idx      int         — absolute time index (for stratified evaluation)
"""
import sys
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import DATA_DIR, DataConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TaxiDemandDataset(Dataset):
    def __init__(
        self,
        split: str,                    # "train" | "val" | "test"
        cfg: DataConfig | None = None,
        processed_dir: Path = DATA_DIR / "processed",
        normalize: bool = True,
    ) -> None:
        assert split in ("train", "val", "test")
        if cfg is None:
            cfg = DataConfig()
        self.cfg = cfg
        self.t_in   = cfg.t_in
        self.h_pred = cfg.h_pred

        demand  = np.load(processed_dir / "demand_matrix.npy")    # [T, N]
        context = np.load(processed_dir / "context_features.npy") # [T, 12]
        splits  = json.loads((processed_dir / "splits.json").read_text())

        if normalize:
            mean = np.load(processed_dir / "demand_mean.npy")     # [1, N]
            std  = np.load(processed_dir / "demand_std.npy")      # [1, N]
            demand = (demand - mean) / std

        self.demand  = demand.astype(np.float32)   # [T, N]
        self.context = context.astype(np.float32)  # [T, 12]
        self.mean    = np.load(processed_dir / "demand_mean.npy").astype(np.float32)
        self.std     = np.load(processed_dir / "demand_std.npy").astype(np.float32)

        t_end = splits["train_end"]
        v_end = splits["val_end"]
        T     = splits["total"]

        if split == "train":
            self.indices = range(self.t_in, t_end)
        elif split == "val":
            self.indices = range(t_end, v_end - self.h_pred + 1)
        else:
            self.indices = range(v_end, T - self.h_pred)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        t = self.indices[idx]
        demand_in  = self.demand[t - self.t_in : t].T            # [N, T_in]
        demand_out = self.demand[t : t + self.h_pred].T          # [N, H_pred]
        context    = self.context[t]                              # [12]
        return {
            "demand_in":  torch.from_numpy(demand_in),
            "context":    torch.from_numpy(context),
            "demand_out": torch.from_numpy(demand_out),
            "t_idx":      torch.tensor(t, dtype=torch.long),
        }

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, N, H_pred] or [B, N] — reverse Z-score normalization.
        mean/std shape [N] → reshaped to [1, N, 1] for correct broadcast.
        """
        mean = torch.from_numpy(self.mean.squeeze(0)).to(x.device)  # [N]
        std  = torch.from_numpy(self.std.squeeze(0)).to(x.device)   # [N]
        # Reshape to [1, N, 1] so it broadcasts along the zone dimension
        if x.dim() == 3:
            mean = mean.unsqueeze(0).unsqueeze(-1)   # [1, N, 1]
            std  = std.unsqueeze(0).unsqueeze(-1)    # [1, N, 1]
        elif x.dim() == 2:
            mean = mean.unsqueeze(0)                 # [1, N]
            std  = std.unsqueeze(0)                  # [1, N]
        return x * std + mean


def get_dataloaders(cfg: DataConfig | None = None, processed_dir: Path = DATA_DIR / "processed") -> dict:
    if cfg is None:
        cfg = DataConfig()

    loaders = {}
    for split in ("train", "val", "test"):
        dataset = TaxiDemandDataset(split, cfg, processed_dir)
        shuffle = (split == "train")
        loaders[split] = DataLoader(
            dataset,
            batch_size=32,
            shuffle=shuffle,
            num_workers=0,        # set to 4 after verifying data pipeline
            pin_memory=True,
            drop_last=(split == "train"),
        )
        logger.info(f"{split}: {len(dataset)} samples")
    return loaders


if __name__ == "__main__":
    loaders = get_dataloaders()
    batch = next(iter(loaders["train"]))
    print("demand_in:", batch["demand_in"].shape)    # [32, 263, 12]
    print("context:",   batch["context"].shape)      # [32, 12]
    print("demand_out:",batch["demand_out"].shape)   # [32, 263, 3]
