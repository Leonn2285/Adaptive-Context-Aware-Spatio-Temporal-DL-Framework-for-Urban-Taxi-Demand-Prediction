"""
Baseline 1: Historical Average (HA)
Predict demand for each zone/slot as the mean demand at that same
15-minute slot across all weeks in the training set.
"""
import numpy as np


class HistoricalAverage:
    """Numpy-only; no PyTorch required."""

    def fit(self, demand: np.ndarray, slots_per_day: int = 96) -> None:
        """
        demand: [T_train, N]
        Computes mean demand per (slot-of-week, zone) across training data.
        """
        T, N = demand.shape
        slots_per_week = slots_per_day * 7
        self.slots_per_week = slots_per_week
        n_weeks = T // slots_per_week

        trimmed = demand[: n_weeks * slots_per_week].reshape(n_weeks, slots_per_week, N)
        self.weekly_mean = trimmed.mean(axis=0)   # [slots_per_week, N]

    def predict(self, t_abs: int, h_pred: int = 3) -> np.ndarray:
        """
        t_abs: absolute time index in the original demand matrix
        returns: [h_pred, N]
        """
        preds = []
        for h in range(h_pred):
            slot = (t_abs + h) % self.slots_per_week
            preds.append(self.weekly_mean[slot])
        return np.stack(preds, axis=0)   # [h_pred, N]

    def predict_batch(self, t_abs_array: np.ndarray, h_pred: int = 3) -> np.ndarray:
        """returns: [len(t_abs_array), N, h_pred]"""
        return np.stack(
            [self.predict(t, h_pred).T for t in t_abs_array], axis=0
        )
