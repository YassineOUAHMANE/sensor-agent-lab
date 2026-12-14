"""Data tools the agent calls: query, validate, extract features, chunk.

Each tool is a plain function plus a JSON-schema style spec in `TOOL_SPECS`, so
the same registry can be handed to an LLM function-calling API or driven by the
deterministic policy in `agent.py`.
"""
from __future__ import annotations

import duckdb
import numpy as np

from .ingest import CHANNELS, SAMPLE_RATE_HZ, WINDOW_LEN

FREQ_BANDS_HZ = [(0.0, 3.0), (3.0, 8.0), (8.0, 25.0)]


def query_windows(con: duckdb.DuckDBPyConnection, split: str,
                  subjects: list[int] | None = None) -> dict[str, np.ndarray]:
    """Return windows of one split as arrays: x (n, 128, 9), activity, subject."""
    where = "w.split = ?"
    params: list = [split]
    if subjects:
        where += f" AND w.subject IN ({', '.join('?' * len(subjects))})"
        params += list(subjects)
    meta = con.execute(
        f"SELECT window_id, subject, activity FROM windows w WHERE {where} ORDER BY window_id",
        params,
    ).fetchnumpy()
    cols = ", ".join(f"s.{c}" for c in CHANNELS)
    flat = con.execute(
        f"SELECT {cols} FROM samples s JOIN windows w USING (window_id) "
        f"WHERE {where} ORDER BY s.window_id, s.step",
        params,
    ).fetchnumpy()
    x = np.stack([flat[c] for c in CHANNELS], axis=-1).astype(np.float32)
    x = x.reshape(len(meta["window_id"]), WINDOW_LEN, len(CHANNELS))
    return {"x": x, "activity": meta["activity"], "subject": meta["subject"]}


def validate(x: np.ndarray, max_abs: float = 8.0) -> dict:
    """Schema and physical-range checks. `ok` is False if any hard check fails."""
    report = {
        "n_windows": int(x.shape[0]),
        "shape_ok": x.ndim == 3 and x.shape[1:] == (WINDOW_LEN, len(CHANNELS)),
        "nan_count": int(np.isnan(x).sum()),
        "out_of_range": int((np.abs(x) > max_abs).sum()),
        # a channel stuck at a constant value usually means a dead sensor
        "flat_channels": [CHANNELS[i] for i in range(x.shape[-1])
                          if float(x[..., i].std()) < 1e-6],
    }
    report["ok"] = (report["shape_ok"] and report["nan_count"] == 0
                    and report["out_of_range"] == 0 and not report["flat_channels"])
    return report


def extract_features(x: np.ndarray) -> np.ndarray:
    """Per-window time-domain and frequency-domain features, shape (n, 9 * 7)."""
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    rms = np.sqrt((x ** 2).mean(axis=1))
    spec = np.abs(np.fft.rfft(x - mean[:, None, :], axis=1)) ** 2
    freqs = np.fft.rfftfreq(x.shape[1], d=1.0 / SAMPLE_RATE_HZ)
    total = spec.sum(axis=1) + 1e-12
    bands = [spec[:, (freqs >= lo) & (freqs < hi), :].sum(axis=1) / total
             for lo, hi in FREQ_BANDS_HZ]
    dominant = freqs[spec.argmax(axis=1)]
    return np.concatenate([mean, std, rms, *bands, dominant], axis=1).astype(np.float32)


def chunk(x: np.ndarray, context: int = 64, horizon: int = 16,
          stride: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window chunking into (past, future) pairs for forecasting."""
    starts = range(0, x.shape[1] - context - horizon + 1, stride)
    past = np.concatenate([x[:, s:s + context] for s in starts])
    future = np.concatenate([x[:, s + context:s + context + horizon] for s in starts])
    return past, future


TOOL_SPECS = [
    {"name": "query_windows",
     "description": "Fetch sensor windows from the time-series store.",
     "parameters": {"type": "object", "properties": {
         "split": {"type": "string", "enum": ["train", "test"]},
         "subjects": {"type": "array", "items": {"type": "integer"}}},
         "required": ["split"]}},
    {"name": "validate",
     "description": "Check shape, NaNs, physical range and dead channels.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "extract_features",
     "description": "Time- and frequency-domain features per window.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "chunk",
     "description": "Sliding-window (past, future) pairs for forecasting.",
     "parameters": {"type": "object", "properties": {
         "context": {"type": "integer"}, "horizon": {"type": "integer"},
         "stride": {"type": "integer"}}}},
]
