"""
GCR Routing Weight Analyzer.
Runs inference on the test set and collects α₁,α₂,α₃ per timestep.
Produces the "killer figure" (Fig 4): routing weights over time with
annotated weather events and special events.
"""
import sys
import json
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.dataset import get_dataloaders
from src.utils.config import DATA_DIR, CHECKPOINT_DIR, FIGURES_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


@torch.no_grad()
def collect_routing_weights(
    model,
    loader,
    edge_index: torch.Tensor | None,
    edge_weight: torch.Tensor | None,
    adj: torch.Tensor | None,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      alphas: [T, 3] routing weights α₁,α₂,α₃ per timestep
      t_indices: [T] absolute time indices
    """
    model.eval()
    all_alpha, all_tidx = [], []

    for batch in loader:
        demand_in = batch["demand_in"].to(device)
        context   = batch["context"].to(device)
        t_idx     = batch["t_idx"]

        _ = model(demand_in, context, edge_index=edge_index, edge_weight=edge_weight, adj=adj)

        alpha = model.last_routing_weights   # [B, 3]
        if alpha is not None:
            all_alpha.append(alpha.cpu().numpy())
            all_tidx.append(t_idx.numpy())

    return np.concatenate(all_alpha, 0), np.concatenate(all_tidx, 0)


def plot_routing_analysis(
    alphas: np.ndarray,
    t_indices: np.ndarray,
    context: np.ndarray,
    timestamps: pd.DatetimeIndex,
    save_path: Path,
    n_days: int = 7,
) -> None:
    """
    Plot α₁(spatial), α₂(temporal), α₃(interaction) over time
    with annotations for rain and event periods.
    """
    # Restrict to first n_days for clarity
    max_t = n_days * 96   # 96 slots/day
    mask  = t_indices < t_indices.min() + max_t
    a     = alphas[mask]
    ts    = timestamps[t_indices[mask]]
    ctx   = context[t_indices[mask]]

    precip     = ctx[:, 1]          # weather precip feature
    event_flag = ctx[:, -1]

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    ax = axes[0]
    ax.plot(ts, a[:, 0], color="#2196F3", label="α₁ (spatial)",      linewidth=1.2)
    ax.plot(ts, a[:, 1], color="#FF9800", label="α₂ (temporal)",     linewidth=1.2)
    ax.plot(ts, a[:, 2], color="#4CAF50", label="α₃ (interaction)",  linewidth=1.2)
    ax.set_ylabel("Routing Weight α", fontsize=11)
    ax.set_title("GCR Routing Weights: Adaptive Response to Contextual Conditions", fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)

    # Annotate rain periods
    rain_mask = precip > 0.5
    if rain_mask.any():
        for start, end in _consecutive_ranges(ts, rain_mask):
            ax.axvspan(start, end, alpha=0.15, color="blue", label="_rain")
        ax.add_patch(mpatches.Patch(alpha=0.15, color="blue", label="Rain"))
        ax.legend(loc="upper right", fontsize=9)

    # Event annotation
    ax2 = axes[1]
    ax2.fill_between(ts, event_flag, alpha=0.4, color="#E91E63", step="mid")
    ax2.set_ylabel("Event Active", fontsize=11)
    ax2.set_yticks([0, 1])
    ax2.set_xlabel("Date", fontsize=11)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved GCR routing plot → {save_path}")
    plt.close()


def _consecutive_ranges(ts, mask):
    """Return (start, end) timestamp pairs for consecutive True ranges."""
    ranges = []
    in_range = False
    for i, (t, m) in enumerate(zip(ts, mask)):
        if m and not in_range:
            start = t
            in_range = True
        elif not m and in_range:
            ranges.append((start, ts[i - 1]))
            in_range = False
    if in_range:
        ranges.append((start, ts[-1]))
    return ranges


def run(model=None, device=None) -> None:
    if model is None:
        from src.models.cast_net.cast_net import CASTNet
        model = CASTNet()
        ckpt  = CHECKPOINT_DIR / "cast_net_default_best.pt"
        if ckpt.exists():
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.eval()

    if device is None:
        device = torch.device("cpu")
    model.to(device)

    processed = DATA_DIR / "processed"
    edge_index  = torch.from_numpy(np.load(processed / "edge_index.npy")).to(device)
    edge_weight = torch.from_numpy(np.load(processed / "edge_weight.npy")).to(device)
    adj         = torch.from_numpy(np.load(processed / "adjacency_normalized.npy")).to(device)
    context     = np.load(processed / "context_features.npy")
    ts_df       = pd.read_csv(processed / "timestamps.csv")
    timestamps  = pd.DatetimeIndex(pd.to_datetime(ts_df["timestamp"]))

    loaders = get_dataloaders()
    alphas, t_indices = collect_routing_weights(model, loaders["test"], edge_index, edge_weight, adj, device)

    np.save(processed / "gcr_alphas.npy",    alphas)
    np.save(processed / "gcr_t_indices.npy", t_indices)

    plot_routing_analysis(
        alphas, t_indices, context, timestamps,
        save_path=FIGURES_DIR / "fig4_gcr_routing_analysis.pdf",
    )

    # Summary statistics
    logger.info("GCR routing weight statistics (test set):")
    rain_mask  = context[t_indices, 1] > 0.5
    event_mask = context[t_indices, -1] > 0.5
    for label, mask in [("All", np.ones(len(alphas), bool)), ("Rain", rain_mask), ("Event", event_mask)]:
        if mask.sum() == 0:
            continue
        a = alphas[mask].mean(axis=0)
        logger.info(f"  {label:8s}: α₁={a[0]:.3f}  α₂={a[1]:.3f}  α₃={a[2]:.3f}")


if __name__ == "__main__":
    run()
