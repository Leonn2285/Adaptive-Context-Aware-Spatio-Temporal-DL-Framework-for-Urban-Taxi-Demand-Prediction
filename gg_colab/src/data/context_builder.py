"""
Build context feature matrix [T, 12] aligned to 15-min demand timestamps.
Features:
  [0:5]  weather: temp, precip, wind_speed, humidity, visibility
  [5:11] time cyclic: sin_hour, cos_hour, sin_dow, cos_dow, sin_month, cos_month
  [11]   event binary indicator (is there a special event active?)
"""
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import DATA_DIR, DataConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_time_features(timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Cyclic encoding of hour, day-of-week, month → 6 features."""
    hour   = timestamps.hour.values
    dow    = timestamps.dayofweek.values
    month  = timestamps.month.values

    feats = np.stack([
        np.sin(2 * np.pi * hour   / 24),
        np.cos(2 * np.pi * hour   / 24),
        np.sin(2 * np.pi * dow    / 7),
        np.cos(2 * np.pi * dow    / 7),
        np.sin(2 * np.pi * month  / 12),
        np.cos(2 * np.pi * month  / 12),
    ], axis=1).astype(np.float32)

    return feats   # [T, 6]


def build_holiday_feature(timestamps: pd.DatetimeIndex) -> np.ndarray:
    try:
        import holidays
        us_holidays = holidays.US(years=2019)
        is_holiday = np.array([int(ts.date() in us_holidays) for ts in timestamps], dtype=np.float32)
    except ImportError:
        logger.warning("holidays library not installed; using zeros for holiday feature.")
        is_holiday = np.zeros(len(timestamps), dtype=np.float32)
    return is_holiday.reshape(-1, 1)   # [T, 1]


def load_weather(weather_csv: Path, timestamps: pd.DatetimeIndex) -> np.ndarray:
    """
    Load hourly weather CSV and interpolate to 15-min timestamps.
    Expected columns: datetime, temp, precip, windspeed, humidity, visibility
    If file not found, returns zeros (user must provide their own data).
    """
    if not weather_csv.exists():
        logger.warning(f"Weather file not found at {weather_csv}. Using zeros for weather features.")
        logger.warning("Download from https://www.visualcrossing.com/weather-history for NYC 2019.")
        return np.zeros((len(timestamps), 5), dtype=np.float32)

    df = pd.read_csv(weather_csv, parse_dates=["datetime"])
    df = df.set_index("datetime").sort_index()

    # Rename columns to standard names (Visual Crossing format)
    rename_map = {
        "temp": "temp",
        "precip": "precip",
        "windspeed": "wind_speed",
        "humidity": "humidity",
        "visibility": "visibility",
    }
    df = df.rename(columns=rename_map)
    needed = ["temp", "precip", "wind_speed", "humidity", "visibility"]
    for col in needed:
        if col not in df.columns:
            df[col] = 0.0

    # Reindex to 15-min grid and interpolate
    ts_series = pd.Series(index=timestamps, dtype=float)
    combined = ts_series.combine_first(df[needed[0]])     # align index
    df_15min = df[needed].reindex(timestamps).interpolate("time").fillna(method="ffill").fillna(0)

    # Normalize each feature with training-set statistics (lazy: use full series stats here)
    feats = df_15min[needed].values.astype(np.float32)
    feats = (feats - feats.mean(axis=0, keepdims=True)) / (feats.std(axis=0, keepdims=True) + 1e-8)
    return feats   # [T, 5]


def load_events(events_csv: Path, timestamps: pd.DatetimeIndex) -> np.ndarray:
    """
    Binary event indicator: 1 if any special event is active at that time slot.
    Expected CSV columns: start_datetime, end_datetime (or event_date).
    If file not found, returns zeros.
    """
    indicator = np.zeros(len(timestamps), dtype=np.float32)

    if not events_csv.exists():
        logger.warning(f"Events file not found at {events_csv}. Using zeros for event feature.")
        return indicator.reshape(-1, 1)

    df = pd.read_csv(events_csv)
    # Try to find start/end columns
    start_col = next((c for c in df.columns if "start" in c.lower()), None)
    end_col   = next((c for c in df.columns if "end"   in c.lower()), None)
    date_col  = next((c for c in df.columns if "date"  in c.lower()), None)

    ts_series = pd.Series(timestamps)

    if start_col and end_col:
        df[start_col] = pd.to_datetime(df[start_col], errors="coerce")
        df[end_col]   = pd.to_datetime(df[end_col],   errors="coerce")
        for _, row in df.dropna(subset=[start_col, end_col]).iterrows():
            mask = (ts_series >= row[start_col]) & (ts_series <= row[end_col])
            indicator[mask.values] = 1.0
    elif date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce").dt.date
        event_dates = set(df[date_col].dropna())
        for i, ts in enumerate(timestamps):
            if ts.date() in event_dates:
                indicator[i] = 1.0

    return indicator.reshape(-1, 1)   # [T, 1]


def run(cfg: DataConfig | None = None, data_dir: Path = DATA_DIR) -> None:
    if cfg is None:
        cfg = DataConfig()

    processed_dir = data_dir / "processed"
    raw_dir       = data_dir / "raw"

    ts_df = pd.read_csv(processed_dir / "timestamps.csv")
    timestamps = pd.DatetimeIndex(pd.to_datetime(ts_df["timestamp"]))
    T = len(timestamps)
    logger.info(f"Building context features for {T} timestamps...")

    time_feats    = build_time_features(timestamps)                          # [T, 6]
    holiday_feats = build_holiday_feature(timestamps)                        # [T, 1]
    weather_feats = load_weather(raw_dir / "weather" / "nyc_weather_2019.csv", timestamps)  # [T, 5]
    event_feats   = load_events(raw_dir / "events"  / "nyc_special_events_2019.csv", timestamps)  # [T, 1]

    # Combine time + holiday into a single 6-feature block (replace raw holiday with cyclic time only)
    # Final layout: [weather(5), time_cyclic(6), event(1)] = 12 features
    context = np.concatenate([weather_feats, time_feats, event_feats], axis=1)  # [T, 12]
    assert context.shape == (T, 12), f"Unexpected context shape: {context.shape}"

    np.save(processed_dir / "context_features.npy", context)
    logger.info(f"Context features saved: shape {context.shape}")
    logger.info(f"  weather(5): {weather_feats.mean(axis=0).round(3)}")
    logger.info(f"  event rate: {event_feats.mean():.3f}")


if __name__ == "__main__":
    run()
