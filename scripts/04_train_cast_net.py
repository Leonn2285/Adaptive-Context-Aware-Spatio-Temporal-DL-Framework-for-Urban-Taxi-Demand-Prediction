#!/usr/bin/env python3
"""
Phase 4: Train CAST-Net to convergence.
Run: python scripts/04_train_cast_net.py
"""
import sys
import json
import numpy as np
import torch
import yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.cast_net.cast_net import CASTNet
from src.data.dataset import get_dataloaders, TaxiDemandDataset
from src.training.trainer import Trainer
from src.utils.config import TrainingConfig, ModelConfig, CHECKPOINT_DIR, DATA_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    cfg_path = Path("experiments/configs/cast_net_default.yaml")
    raw_cfg  = yaml.safe_load(cfg_path.read_text())

    torch.manual_seed(raw_cfg["training"].get("seed", 42))
    np.random.seed(raw_cfg["training"].get("seed", 42))

    # Load processed graph
    processed_dir = DATA_DIR / "processed"
    edge_index  = torch.from_numpy(np.load(processed_dir / "edge_index.npy"))
    edge_weight = torch.from_numpy(np.load(processed_dir / "edge_weight.npy"))
    adj         = torch.from_numpy(np.load(processed_dir / "adjacency_normalized.npy"))

    # Dataloaders
    loaders = get_dataloaders()
    train_ds = loaders["train"].dataset

    # Model
    m = raw_cfg["model"]
    model = CASTNet(
        n_zones=m["n_zones"], t_in=m["t_in"], h_pred=m["h_pred"],
        hidden_dim=m["hidden_dim"], n_gcn_layers=m["n_gcn_layers"],
        dilations=m["dilations"], n_heads=m["n_heads"], stim_heads=m["stim_heads"],
        dropout=m["dropout"],
    )
    logger.info(f"CAST-Net parameters: {model.count_parameters():,}")

    # Training config
    t = raw_cfg["training"]
    train_cfg = TrainingConfig(
        batch_size=t["batch_size"], lr=t["lr"], weight_decay=t["weight_decay"],
        max_epochs=t["max_epochs"], patience=t["patience"],
        grad_clip_norm=t["grad_clip_norm"], huber_delta=t["huber_delta"],
        spatial_reg_weight=t["spatial_reg_weight"], cosine_T0=t["cosine_T0"],
        mixed_precision=t["mixed_precision"], seed=t["seed"],
    )

    trainer = Trainer(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        cfg=train_cfg,
        adj=adj,
        edge_index=edge_index,
        edge_weight=edge_weight,
        denormalize_fn=train_ds.denormalize,
        experiment_name=raw_cfg.get("experiment_name", "cast_net_default"),
    )
    results = trainer.fit()
    logger.info(f"Training complete. Best val MAE: {results['best_val_mae']:.4f}")


if __name__ == "__main__":
    main()
