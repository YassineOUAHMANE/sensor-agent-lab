"""Training, evaluation and KPI measurement."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from .models import MaskedAutoencoder, build_forecaster


class Scaler:
    """Per-channel z-score fitted on training data only."""

    def __init__(self, x: np.ndarray):
        self.mean = x.reshape(-1, x.shape[-1]).mean(0)
        self.std = x.reshape(-1, x.shape[-1]).std(0) + 1e-6

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


def _batches(n: int, size: int, shuffle: bool, gen: torch.Generator):
    idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, size):
        yield idx[i:i + size]


def fit(model: nn.Module, x: np.ndarray, y: np.ndarray, epochs: int = 5,
        lr: float = 1e-3, batch: int = 256, seed: int = 0) -> float:
    """Train with MSE; returns wall-clock training time in seconds."""
    gen = torch.Generator().manual_seed(seed)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for b in _batches(len(xt), batch, True, gen):
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(xt[b]), yt[b])
            loss.backward()
            opt.step()
    return time.perf_counter() - t0


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, batch: int = 1024) -> np.ndarray:
    model.eval()
    xt = torch.from_numpy(x)
    return torch.cat([model(xt[i:i + batch]) for i in range(0, len(xt), batch)]).numpy()


@torch.no_grad()
def latency_ms(model: nn.Module, x: np.ndarray, runs: int = 50) -> float:
    """Median single-window CPU inference latency."""
    model.eval()
    one = torch.from_numpy(x[:1])
    for _ in range(5):
        model(one)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(one)
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def error_kpis(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    err = pred - target
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean())}


def naive_kpis(past: np.ndarray, future: np.ndarray) -> dict[str, float]:
    """Persistence baseline: repeat the last observed sample."""
    pred = np.repeat(past[:, -1:], future.shape[1], axis=1)
    return error_kpis(pred, future)


def run_experiment(cfg: dict, train: tuple, val: tuple, epochs: int = 5,
                   seed: int = 0) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    (xtr, ytr), (xva, yva) = train, val
    model = build_forecaster(cfg, xtr.shape[-1], xtr.shape[1], ytr.shape[1])
    train_s = fit(model, xtr, ytr, epochs=epochs, lr=cfg.get("lr", 1e-3), seed=seed)
    kpis = error_kpis(predict(model, xva), yva)
    kpis.update(
        latency_ms=latency_ms(model, xva),
        params=sum(p.numel() for p in model.parameters()),
        train_s=train_s,
    )
    return model, kpis


def pretrain_mae(x: np.ndarray, epochs: int = 10, seed: int = 0) -> MaskedAutoencoder:
    """Self-supervised masked reconstruction on unlabeled windows."""
    torch.manual_seed(seed)
    mae = MaskedAutoencoder(x.shape[-1], length=x.shape[1])
    gen = torch.Generator().manual_seed(seed)
    xt = torch.from_numpy(x)
    opt = torch.optim.AdamW(mae.parameters(), lr=1e-3)
    mae.train()
    for _ in range(epochs):
        for b in _batches(len(xt), 256, True, gen):
            opt.zero_grad()
            loss = mae(xt[b])
            loss.backward()
            opt.step()
    return mae


def linear_probe(z_tr: np.ndarray, y_tr: np.ndarray, z_te: np.ndarray,
                 y_te: np.ndarray, epochs: int = 200) -> float:
    """Accuracy of a softmax classifier trained on frozen embeddings."""
    classes = sorted(set(y_tr))
    lookup = {c: i for i, c in enumerate(classes)}
    ytr = torch.tensor([lookup[c] for c in y_tr])
    yte = torch.tensor([lookup[c] for c in y_te])
    mu, sd = z_tr.mean(0), z_tr.std(0) + 1e-6
    ztr = torch.from_numpy((z_tr - mu) / sd).float()
    zte = torch.from_numpy((z_te - mu) / sd).float()
    clf = nn.Linear(ztr.shape[1], len(classes))
    opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
    for _ in range(epochs):
        opt.zero_grad()
        nn.functional.cross_entropy(clf(ztr), ytr).backward()
        opt.step()
    return float((clf(zte).argmax(1) == yte).float().mean())
