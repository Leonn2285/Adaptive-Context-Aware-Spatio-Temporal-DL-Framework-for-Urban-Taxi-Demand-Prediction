#!/usr/bin/env python3
"""
Phase 4: Run ablation study — train 4 CAST-Net variants.
Produces experiments/results/ablation_table.csv
"""
import sys
import csv
import numpy as np
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import get_dataloaders
from src.training.trainer import Trainer
from src.training.metrics import compute_all_metrics
from src.utils.config import TrainingConfig, DATA_DIR, CHECKPOINT_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

ABLATIONS = {
    "cast_net_no_gcr":     "src.models.ablations.cast_net_no_gcr.CASTNetNoGCR",
    "cast_net_no_context": "src.models.ablations.cast_net_no_context.CASTNetNoContext",
    "cast_net_no_graph":   "src.models.ablations.cast_net_no_graph.CASTNetNoGraph",
    "cast_net_no_stim":    "src.models.ablations.cast_net_no_stim.CASTNetNoSTIM",
}

def import_class(dotted_path: str):
    module_path, class_name = dotted_path.rsplit(".", 1)
    import importlib
    mod = importlib.import_module(module_path)
    return getattr(mod, class_name)


def main():
    processed = DATA_DIR / "processed"
    edge_index  = torch.from_numpy(np.load(processed / "edge_index.npy"))
    edge_weight = torch.from_numpy(np.load(processed / "edge_weight.npy"))
    adj         = torch.from_numpy(np.load(processed / "adjacency_normalized.npy"))
    loaders     = get_dataloaders()

    cfg = TrainingConfig(max_epochs=50, patience=10)

    rows = []
    for name, class_path in ABLATIONS.items():
        logger.info(f"Training ablation: {name}")
        ModelClass = import_class(class_path)
        model = ModelClass()

        trainer = Trainer(
            model=model,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            cfg=cfg,
            adj=adj,
            edge_index=edge_index,
            edge_weight=edge_weight,
            denormalize_fn=loaders["train"].dataset.denormalize,
            experiment_name=name,
        )
        trainer.fit()

        # Evaluate on test set
        preds, targets = trainer.evaluate(loaders["test"])
        metrics = compute_all_metrics(preds.flatten(), targets.flatten())
        rows.append({"model": name, **metrics})
        logger.info(f"  {name}: MAE={metrics['MAE']:.4f}")

    out_path = Path("experiments/results/ablation_table.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Ablation results saved to {out_path}")


if __name__ == "__main__":
    main()
