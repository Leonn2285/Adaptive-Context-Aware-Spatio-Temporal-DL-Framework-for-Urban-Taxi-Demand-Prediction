"""
Build dual adjacency matrices for the NYC taxi zone graph:
  A_dist  — Gaussian-kernel geographic distance
  A_flow  — OD flow cosine similarity from historical demand
Combined: A = dist_weight * A_dist + flow_weight * A_flow
"""
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import DATA_DIR, ModelConfig
from src.utils.geo_utils import haversine_distance, gaussian_kernel
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_zone_centroids(zones_dir: Path) -> pd.DataFrame:
    try:
        import geopandas as gpd
        gdf = gpd.read_file(zones_dir / "taxi_zones.shp")
        gdf = gdf.to_crs("EPSG:4326")
        gdf["centroid"] = gdf.geometry.centroid
        gdf["lat"] = gdf["centroid"].y
        gdf["lon"] = gdf["centroid"].x
        return gdf[["LocationID", "zone", "borough", "lat", "lon"]].rename(columns={"LocationID": "zone_id"})
    except Exception as e:
        logger.warning(f"Could not load shapefile ({e}). Using placeholder centroids.")
        # Fallback: approximate centroids for testing
        n = 263
        np.random.seed(42)
        return pd.DataFrame({
            "zone_id": range(1, n + 1),
            "zone": [f"Zone {i}" for i in range(1, n + 1)],
            "borough": ["Manhattan"] * n,
            "lat": np.random.uniform(40.50, 40.92, n),
            "lon": np.random.uniform(-74.26, -73.70, n),
        })


def build_distance_adj(zones_df: pd.DataFrame, sigma_km: float = 1.0, threshold_km: float = 3.0) -> np.ndarray:
    N = len(zones_df)
    lats = zones_df["lat"].values
    lons = zones_df["lon"].values
    A = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(i + 1, N):
            d = haversine_distance(lats[i], lons[i], lats[j], lons[j])
            if d <= threshold_km:
                w = gaussian_kernel(d, sigma_km)
                A[i, j] = w
                A[j, i] = w
    np.fill_diagonal(A, 1.0)
    return A


def build_flow_adj(demand_matrix: np.ndarray, train_end_idx: int) -> np.ndarray:
    """OD flow similarity: cosine similarity between zone demand vectors."""
    X = demand_matrix[:train_end_idx].T   # [N, T_train]
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    X_norm = X / norms
    A_flow = X_norm @ X_norm.T           # cosine similarity [N, N]
    A_flow = np.clip(A_flow, 0, None)    # keep only positive similarity
    np.fill_diagonal(A_flow, 1.0)
    return A_flow.astype(np.float32)


def normalize_adj(A: np.ndarray) -> np.ndarray:
    """Symmetric normalization: D^{-1/2} A D^{-1/2}"""
    degree = A.sum(axis=1)
    d_inv_sqrt = np.where(degree > 0, 1.0 / np.sqrt(degree), 0.0)
    D_inv_sqrt = np.diag(d_inv_sqrt)
    return D_inv_sqrt @ A @ D_inv_sqrt


def run(cfg: ModelConfig | None = None, data_dir: Path = DATA_DIR) -> None:
    if cfg is None:
        cfg = ModelConfig()

    processed_dir = data_dir / "processed"
    zones_dir     = data_dir / "raw" / "taxi_zones"

    logger.info("Loading zone metadata...")
    zones_df = load_zone_centroids(zones_dir)
    zones_df = zones_df.sort_values("zone_id").reset_index(drop=True)
    zones_df.to_csv(processed_dir / "zone_metadata.csv", index=False)

    logger.info("Building distance adjacency (may take a few minutes)...")
    A_dist = build_distance_adj(zones_df, sigma_km=1.5, threshold_km=4.0)

    logger.info("Building flow adjacency...")
    demand = np.load(processed_dir / "demand_matrix.npy")
    splits = json.loads((processed_dir / "splits.json").read_text())
    A_flow = build_flow_adj(demand, splits["train_end"])

    logger.info("Combining adjacency matrices...")
    A = cfg.dist_weight * A_dist + cfg.flow_weight * A_flow
    A_norm = normalize_adj(A)

    np.save(processed_dir / "adjacency_dist.npy", A_dist)
    np.save(processed_dir / "adjacency_flow.npy", A_flow)
    np.save(processed_dir / "adjacency_combined.npy", A)
    np.save(processed_dir / "adjacency_normalized.npy", A_norm)

    # Save as edge_index + edge_weight for PyG
    rows, cols = np.where(A_norm > 1e-4)
    edge_index = np.stack([rows, cols], axis=0).astype(np.int64)
    edge_weight = A_norm[rows, cols].astype(np.float32)
    np.save(processed_dir / "edge_index.npy", edge_index)
    np.save(processed_dir / "edge_weight.npy", edge_weight)

    logger.info(f"Graph: {len(zones_df)} nodes, {edge_index.shape[1]} edges")
    logger.info(f"A_dist sparsity: {(A_dist > 0).mean():.3f} | A_flow mean: {A_flow.mean():.3f}")


if __name__ == "__main__":
    run()
