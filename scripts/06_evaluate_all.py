#!/usr/bin/env python3
"""
Phase 4: Evaluate all models on the test set.
Produces experiments/results/metrics_table.csv
"""
import sys
import csv
import json
import numpy as np
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import get_dataloaders
from src.training.metrics import compute_all_metrics, compute_per_horizon, stratified_metrics
from src.utils.config import DATA_DIR, CHECKPOINT_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)
RESULTS_DIR = Path("experiments/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_model(model_name: str, checkpoint_dir: Path, device: torch.device):
    from src.utils.config import DATA_DIR
    processed = DATA_DIR / "processed"
    edge_index  = torch.from_numpy(np.load(processed / "edge_index.npy")).to(device)
    edge_weight = torch.from_numpy(np.load(processed / "edge_weight.npy")).to(device)
    adj         = torch.from_numpy(np.load(processed / "adjacency_normalized.npy")).to(device)

    if model_name == "cast_net":
        from src.models.cast_net.cast_net import CASTNet
        model = CASTNet()
    elif model_name == "conv_lstm":
        from src.models.baselines.conv_lstm import ConvLSTMBaseline
        model = ConvLSTMBaseline()
    elif model_name == "dcrnn":
        from src.models.baselines.dcrnn import DCRNNBaseline
        model = DCRNNBaseline()
    elif model_name == "stgcn":
        from src.models.baselines.stgcn import STGCNBaseline
        model = STGCNBaseline()
    elif model_name == "astgcn":
        from src.models.baselines.astgcn import ASTGCNBaseline
        model = ASTGCNBaseline()
    else:
        raise ValueError(f"Unknown model: {model_name}")

    ckpt = checkpoint_dir / f"{model_name}_best.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device))
        logger.info(f"Loaded {model_name} from {ckpt}")
    else:
        logger.warning(f"No checkpoint found for {model_name}; using random weights.")

    model.to(device).eval()
    return model, edge_index, edge_weight, adj


@torch.no_grad()
def evaluate_model(model, loader, edge_index, edge_weight, adj, denorm_fn, device):
    all_pred, all_target = [], []
    for batch in loader:
        demand_in  = batch["demand_in"].to(device)
        context    = batch["context"].to(device)
        demand_out = batch["demand_out"].to(device)
        try:
            pred = model(demand_in, context, edge_index=edge_index, edge_weight=edge_weight, adj=adj)
        except TypeError:
            try:
                pred = model(demand_in, adj=adj)
            except TypeError:
                pred = model(demand_in)
        if denorm_fn:
            pred       = denorm_fn(pred)
            demand_out = denorm_fn(demand_out)
        all_pred.append(pred.cpu().numpy())
        all_target.append(demand_out.cpu().numpy())
    return np.concatenate(all_pred, 0), np.concatenate(all_target, 0)


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    loaders  = get_dataloaders()
    test_dl  = loaders["test"]
    denorm   = test_dl.dataset.denormalize
    ckpt_dir = CHECKPOINT_DIR

    models_to_eval = ["cast_net", "conv_lstm", "dcrnn", "stgcn", "astgcn"]
    rows = []

    for name in models_to_eval:
        logger.info(f"Evaluating {name}...")
        try:
            model, ei, ew, adj = load_model(name, ckpt_dir, device)
            preds, targets = evaluate_model(model, test_dl, ei, ew, adj, denorm, device)
            metrics = compute_all_metrics(preds.flatten(), targets.flatten())
            horizon = compute_per_horizon(preds, targets)
            row = {"model": name, **metrics}
            for h_key, h_vals in horizon.items():
                for k, v in h_vals.items():
                    row[f"{h_key}_{k}"] = v
            rows.append(row)
            logger.info(f"  {name}: MAE={metrics['MAE']:.4f} RMSE={metrics['RMSE']:.4f}")
        except Exception as e:
            logger.error(f"Failed to evaluate {name}: {e}")

    # Write CSV
    if rows:
        fieldnames = list(rows[0].keys())
        out_path = RESULTS_DIR / "metrics_table.csv"
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"Results saved to {out_path}")
        # Pretty print
        header = f"{'Model':<20} {'MAE':>8} {'RMSE':>8} {'MAPE':>8} {'R2':>8}"
        print("\n" + "=" * len(header))
        print(header)
        print("=" * len(header))
        for r in rows:
            print(f"{r['model']:<20} {r['MAE']:>8.4f} {r['RMSE']:>8.4f} {r['MAPE']:>8.2f} {r['R2']:>8.4f}")


if __name__ == "__main__":
    main()
