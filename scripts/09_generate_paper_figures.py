#!/usr/bin/env python3
"""
Phase 7: Generate all paper figures in publication-ready PDF format.
Run: python scripts/09_generate_paper_figures.py
Figures saved to paper/figures/
"""
import sys
import csv
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.config import DATA_DIR, FIGURES_DIR, RESULTS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Publication style
plt.rcParams.update({
    "font.family":  "serif",
    "font.size":    11,
    "axes.titlesize": 12,
    "figure.dpi":   150,
    "savefig.bbox": "tight",
    "savefig.dpi":  300,
})


# ─── Fig 2: NYC Demand Spatial Distribution ──────────────────────────────────
def fig2_demand_map():
    try:
        import geopandas as gpd
        demand = np.load(DATA_DIR / "processed" / "demand_matrix.npy")
        mean_demand = demand.mean(axis=0)   # [N]

        gdf = gpd.read_file(DATA_DIR / "raw" / "taxi_zones" / "taxi_zones.shp").to_crs("EPSG:4326")
        gdf["mean_demand"] = [mean_demand[i] if i < len(mean_demand) else 0 for i in range(len(gdf))]

        fig, ax = plt.subplots(figsize=(8, 7))
        gdf.plot(column="mean_demand", ax=ax, cmap="YlOrRd", legend=True,
                 legend_kwds={"label": "Mean demand (trips/15min)", "shrink": 0.6})
        ax.set_title("NYC Taxi Zone Mean Pickup Demand (Jan–Jun 2019)")
        ax.set_axis_off()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "fig2_nyc_demand_heatmap.pdf")
        plt.close()
        logger.info("Fig 2 saved.")
    except Exception as e:
        logger.warning(f"Fig 2 skipped: {e}")


# ─── Fig 3: Temporal Demand Patterns ─────────────────────────────────────────
def fig3_temporal_patterns():
    try:
        demand = np.load(DATA_DIR / "processed" / "demand_matrix.npy")
        ts_df  = pd.read_csv(DATA_DIR / "processed" / "timestamps.csv")
        timestamps = pd.DatetimeIndex(pd.to_datetime(ts_df["timestamp"]))
        total_demand = demand.sum(axis=1)

        df = pd.DataFrame({"demand": total_demand, "hour": timestamps.hour, "dow": timestamps.dayofweek})

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        # (a) Hour of day
        hourly = df.groupby("hour")["demand"].mean()
        axes[0].plot(hourly.index, hourly.values, color="#FF9800", linewidth=2)
        axes[0].fill_between(hourly.index, hourly.values, alpha=0.3, color="#FF9800")
        axes[0].set_title("(a) Average Demand by Hour")
        axes[0].set_xlabel("Hour of Day")
        axes[0].set_ylabel("Total Demand (trips/15min)")
        axes[0].grid(alpha=0.3)
        axes[0].axvspan(7, 9, alpha=0.15, color="red", label="AM Peak")
        axes[0].axvspan(17, 19, alpha=0.15, color="blue", label="PM Peak")
        axes[0].legend(fontsize=9)

        # (b) Day of week
        dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        weekly = df.groupby("dow")["demand"].mean()
        colors = ["#2196F3"] * 5 + ["#FF9800"] * 2
        axes[1].bar(dow_names, weekly.values, color=colors)
        axes[1].set_title("(b) Average Demand by Day of Week")
        axes[1].set_xlabel("Day of Week")
        axes[1].grid(alpha=0.3, axis="y")

        # (c) Heatmap: hour × dow
        pivot = df.groupby(["dow", "hour"])["demand"].mean().unstack()
        sns.heatmap(pivot, ax=axes[2], cmap="YlOrRd", xticklabels=4,
                    yticklabels=dow_names, cbar_kws={"label": "Demand"})
        axes[2].set_title("(c) Demand Heatmap (Hour × Day)")
        axes[2].set_xlabel("Hour of Day")

        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "fig3_temporal_patterns.pdf")
        plt.close()
        logger.info("Fig 3 saved.")
    except Exception as e:
        logger.warning(f"Fig 3 skipped: {e}")


# ─── Fig 6: Model Comparison Bar Chart ───────────────────────────────────────
def fig6_comparison():
    results_path = RESULTS_DIR / "metrics_table.csv"
    if not results_path.exists():
        logger.warning("Fig 6 skipped: metrics_table.csv not found. Run script 06 first.")
        return

    df = pd.read_csv(results_path)
    models = df["model"].tolist()
    mae    = df["MAE"].tolist()
    rmse   = df["RMSE"].tolist()

    x  = np.arange(len(models))
    w  = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - w/2, mae,  w, label="MAE",  color="#2196F3", alpha=0.85)
    bars2 = ax.bar(x + w/2, rmse, w, label="RMSE", color="#FF9800", alpha=0.85)

    ax.set_xlabel("Model")
    ax.set_ylabel("Error (trips/zone/15min)")
    ax.set_title("Performance Comparison: All Models on NYC TLC Test Set (June 2019)")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in models], fontsize=9)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    # Highlight CAST-Net bar
    cast_idx = models.index("cast_net") if "cast_net" in models else -1
    if cast_idx >= 0:
        for bar in [bars1[cast_idx], bars2[cast_idx]]:
            bar.set_edgecolor("gold")
            bar.set_linewidth(2)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_comparison_table.pdf")
    plt.close()
    logger.info("Fig 6 saved.")


# ─── Fig 7: Ablation Study ────────────────────────────────────────────────────
def fig7_ablation():
    ablation_path = RESULTS_DIR / "ablation_table.csv"
    if not ablation_path.exists():
        logger.warning("Fig 7 skipped: ablation_table.csv not found. Run script 07 first.")
        return

    df = pd.read_csv(ablation_path)
    # Add full CAST-Net row if available
    full_path = RESULTS_DIR / "metrics_table.csv"
    if full_path.exists():
        full_df = pd.read_csv(full_path)
        cast_row = full_df[full_df["model"] == "cast_net"]
        df = pd.concat([cast_row, df], ignore_index=True)

    labels = [m.replace("cast_net_", "w/o ").replace("cast_net", "Full CAST-Net") for m in df["model"]]
    mae    = df["MAE"].values

    colors = ["#4CAF50"] + ["#FF5722"] * (len(labels) - 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(labels, mae, color=colors, alpha=0.85)
    ax.set_xlabel("MAE (trips/zone/15min)")
    ax.set_title("Ablation Study: Contribution of Each CAST-Net Component")
    ax.grid(alpha=0.3, axis="x")

    for bar, val in zip(bars, mae):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig7_ablation_study.pdf")
    plt.close()
    logger.info("Fig 7 saved.")


if __name__ == "__main__":
    print("=" * 60)
    print("Generating paper figures...")
    print("=" * 60)
    fig2_demand_map()
    fig3_temporal_patterns()
    fig6_comparison()
    fig7_ablation()
    print(f"Figures saved to {FIGURES_DIR}")
