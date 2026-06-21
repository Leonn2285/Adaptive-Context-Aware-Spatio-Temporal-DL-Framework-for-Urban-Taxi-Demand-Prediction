"""
Evaluation metrics for taxi demand prediction.
All metrics computed on de-normalized (original scale) predictions.
Includes stratified evaluation by context conditions (rain, events, peak hours).
"""
import numpy as np
import torch
from typing import Optional


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.abs(pred - target).mean())


def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(((pred - target) ** 2).mean()))


def mape(pred: np.ndarray, target: np.ndarray, eps: float = 5.0) -> float:
    mask = target > eps
    if mask.sum() == 0:
        return float("nan")
    return float((np.abs(pred[mask] - target[mask]) / target[mask]).mean() * 100)


def smape(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    denom = np.abs(pred) + np.abs(target) + eps
    return float((2 * np.abs(pred - target) / denom).mean() * 100)


def r2_score(pred: np.ndarray, target: np.ndarray) -> float:
    ss_res = ((pred - target) ** 2).sum()
    ss_tot = ((target - target.mean()) ** 2).sum()
    return float(1 - ss_res / (ss_tot + 1e-8))


def compute_all_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    """pred, target: [T, N, H_pred] or [T*N*H]"""
    return {
        "MAE":   mae(pred, target),
        "RMSE":  rmse(pred, target),
        "MAPE":  mape(pred, target),
        "SMAPE": smape(pred, target),
        "R2":    r2_score(pred, target),
    }


def compute_per_horizon(pred: np.ndarray, target: np.ndarray) -> dict:
    """pred, target: [T, N, H_pred]"""
    results = {}
    for h in range(pred.shape[-1]):
        h_label = f"t+{h+1}"
        results[h_label] = compute_all_metrics(pred[:, :, h], target[:, :, h])
    return results


# --- Stratified evaluation ---

def is_peak_hour(timestamps_hour: np.ndarray) -> np.ndarray:
    """Morning peak: 7–9, Evening peak: 17–19."""
    return ((timestamps_hour >= 7) & (timestamps_hour <= 9)) | \
           ((timestamps_hour >= 17) & (timestamps_hour <= 19))


def stratified_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    context: np.ndarray,
    timestamps_hour: Optional[np.ndarray] = None,
) -> dict:
    """
    pred, target: [T, N, H_pred]
    context: [T, 12] (weather(5) + time(6) + event(1))
    timestamps_hour: [T] hour-of-day values
    """
    results = {}

    # Rain: precip feature (index 1 in weather block) > threshold
    precip = context[:, 1]       # raw (Z-scored); >0 means above-average rain
    rain_mask = precip > 0.5
    results["rain"] = compute_all_metrics(pred[rain_mask], target[rain_mask]) if rain_mask.sum() > 0 else {}
    results["no_rain"] = compute_all_metrics(pred[~rain_mask], target[~rain_mask])

    # Event
    event_mask = context[:, -1] > 0.5
    results["event"]    = compute_all_metrics(pred[event_mask], target[event_mask]) if event_mask.sum() > 0 else {}
    results["no_event"] = compute_all_metrics(pred[~event_mask], target[~event_mask])

    # Peak hours
    if timestamps_hour is not None:
        peak_mask = is_peak_hour(timestamps_hour)
        results["peak"]     = compute_all_metrics(pred[peak_mask], target[peak_mask]) if peak_mask.sum() > 0 else {}
        results["off_peak"] = compute_all_metrics(pred[~peak_mask], target[~peak_mask])

    return results
