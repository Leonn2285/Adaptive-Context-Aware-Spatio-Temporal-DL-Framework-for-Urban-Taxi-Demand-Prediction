"""
Aggregate NYC TLC trip records into a demand matrix [T, N].
T = 15-minute time slots from 2019-01-01 to 2019-06-30
N = 263 NYC taxi zones
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import DATA_DIR, DataConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

VALID_ZONE_IDS = set(range(1, 264))   # zones 1–263
START = "2019-01-01"
END   = "2019-06-30 23:45:00"


def load_parquets(raw_dir: Path) -> pd.DataFrame:
    files = sorted(raw_dir.glob("yellow_tripdata_2019-0*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {raw_dir}. Run downloader first.")
    frames = []
    for f in tqdm(files, desc="Loading parquets"):
        df = pd.read_parquet(f, columns=["tpep_pickup_datetime", "PULocationID", "passenger_count"])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"tpep_pickup_datetime": "pickup_dt", "PULocationID": "zone"})
    df["pickup_dt"] = pd.to_datetime(df["pickup_dt"], errors="coerce")
    df = df.dropna(subset=["pickup_dt"])
    df = df[(df["pickup_dt"] >= START) & (df["pickup_dt"] <= END)]
    df = df[df["zone"].isin(VALID_ZONE_IDS)]
    df = df[df["passenger_count"] > 0]
    return df


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    df["slot"] = df["pickup_dt"].dt.floor("15min")
    counts = df.groupby(["slot", "zone"]).size().reset_index(name="demand")
    return counts


def build_demand_matrix(counts: pd.DataFrame, cfg: DataConfig) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Return demand matrix [T, N] and the corresponding timestamps."""
    timestamps = pd.date_range(start=START, end=END, freq="15min")
    T = len(timestamps)
    N = cfg.n_zones
    matrix = np.zeros((T, N), dtype=np.float32)

    ts_index = {t: i for i, t in enumerate(timestamps)}
    for _, row in tqdm(counts.iterrows(), total=len(counts), desc="Filling matrix"):
        t_idx = ts_index.get(row["slot"])
        z_idx = int(row["zone"]) - 1          # 0-indexed
        if t_idx is not None and 0 <= z_idx < N:
            matrix[t_idx, z_idx] = row["demand"]

    return matrix, timestamps


def compute_stats(matrix: np.ndarray, train_end_idx: int) -> tuple[np.ndarray, np.ndarray]:
    train = matrix[:train_end_idx]
    mean = train.mean(axis=0, keepdims=True)
    std  = train.std(axis=0, keepdims=True) + 1e-8
    return mean, std


def run(cfg: DataConfig | None = None) -> None:
    if cfg is None:
        cfg = DataConfig()

    processed_dir = cfg.processed_dir
    processed_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading parquets...")
    df = load_parquets(cfg.raw_dir / "nyc_tlc")

    logger.info("Cleaning trips...")
    df = clean(df)

    logger.info("Aggregating to 15-min slots...")
    counts = aggregate(df)

    logger.info("Building demand matrix...")
    matrix, timestamps = build_demand_matrix(counts, cfg)

    # Compute train/val/test split indices
    train_end = pd.Timestamp(cfg.train_end + " 23:45:00")
    val_end   = pd.Timestamp(cfg.val_end   + " 23:45:00")
    train_end_idx = int(np.searchsorted(timestamps, train_end)) + 1
    val_end_idx   = int(np.searchsorted(timestamps, val_end))   + 1

    mean, std = compute_stats(matrix, train_end_idx)

    np.save(processed_dir / "demand_matrix.npy", matrix)
    np.save(processed_dir / "demand_mean.npy",   mean)
    np.save(processed_dir / "demand_std.npy",    std)

    import json
    splits = {"train_end": train_end_idx, "val_end": val_end_idx, "total": len(timestamps)}
    (processed_dir / "splits.json").write_text(json.dumps(splits, indent=2))

    pd.Series(timestamps).to_csv(processed_dir / "timestamps.csv", index=False, header=["timestamp"])

    logger.info(f"Demand matrix shape: {matrix.shape}")
    logger.info(f"Train: 0–{train_end_idx} | Val: {train_end_idx}–{val_end_idx} | Test: {val_end_idx}–{len(timestamps)}")
    logger.info(f"Saved to {processed_dir}")


if __name__ == "__main__":
    run()
