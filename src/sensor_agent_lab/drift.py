"""Drift metrics and dynamic thresholds used to detect model decay."""
from __future__ import annotations

import numpy as np


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index of one feature, quantile bins from reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference) + 1e-6
    cur = np.histogram(current, edges)[0] / len(current) + 1e-6
    return float(((cur - ref) * np.log(cur / ref)).sum())


def feature_drift(ref_feats: np.ndarray, cur_feats: np.ndarray) -> dict:
    """Mean and max PSI over all features."""
    scores = np.array([psi(ref_feats[:, j], cur_feats[:, j]) for j in range(ref_feats.shape[1])])
    return {"psi_mean": float(scores.mean()), "psi_max": float(scores.max()),
            "psi_top_feature": int(scores.argmax())}


class DynamicThreshold:
    """Flags a KPI value as decayed when it leaves median + k * MAD of its history.

    The band adapts as healthy observations accumulate, instead of a fixed
    hand-picked cut-off. A floor on the MAD avoids alarms on tiny noise.
    """

    def __init__(self, k: float = 4.0, min_history: int = 3, rel_floor: float = 0.02):
        self.k, self.min_history, self.rel_floor = k, min_history, rel_floor
        self.history: list[float] = []

    def limit(self) -> float | None:
        if len(self.history) < self.min_history:
            return None
        h = np.array(self.history)
        med = float(np.median(h))
        mad = max(float(np.median(np.abs(h - med))), self.rel_floor * med)
        return med + self.k * mad

    def check(self, value: float) -> bool:
        """Return True if `value` is a decay; healthy values join the history."""
        lim = self.limit()
        decayed = lim is not None and value > lim
        if not decayed:
            self.history.append(value)
        return decayed
