"""Forecasting backends and a masked autoencoder for self-supervised pre-training.

All forecasters map (batch, context, channels) -> (batch, horizon, channels) and
are built from a plain config dict, so the agent can mutate and swap them.
"""
from __future__ import annotations

import torch
from torch import nn


class CNNForecaster(nn.Module):
    def __init__(self, channels: int, context: int, horizon: int,
                 hidden: int = 64, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        blocks, c_in = [], channels
        for _ in range(layers):
            blocks += [nn.Conv1d(c_in, hidden, 5, padding=2), nn.GELU(), nn.Dropout(dropout)]
            c_in = hidden
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden * context, horizon * channels)
        self.horizon, self.channels = horizon, channels

    def forward(self, x):
        h = self.body(x.transpose(1, 2)).flatten(1)
        return self.head(h).view(-1, self.horizon, self.channels)


class LSTMForecaster(nn.Module):
    def __init__(self, channels: int, context: int, horizon: int,
                 hidden: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.rnn = nn.LSTM(channels, hidden, layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, horizon * channels)
        self.horizon, self.channels = horizon, channels

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).view(-1, self.horizon, self.channels)


class TransformerForecaster(nn.Module):
    def __init__(self, channels: int, context: int, horizon: int,
                 hidden: int = 64, layers: int = 2, dropout: float = 0.1, heads: int = 4):
        super().__init__()
        self.embed = nn.Linear(channels, hidden)
        self.pos = nn.Parameter(torch.zeros(1, context, hidden))
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(hidden * context, horizon * channels)
        self.horizon, self.channels = horizon, channels

    def forward(self, x):
        h = self.encoder(self.embed(x) + self.pos)
        return self.head(h.flatten(1)).view(-1, self.horizon, self.channels)


BACKENDS = {"cnn": CNNForecaster, "lstm": LSTMForecaster, "transformer": TransformerForecaster}


def build_forecaster(cfg: dict, channels: int, context: int, horizon: int) -> nn.Module:
    kwargs = {k: cfg[k] for k in ("hidden", "layers", "dropout") if k in cfg}
    return BACKENDS[cfg["arch"]](channels, context, horizon, **kwargs)


class MaskedAutoencoder(nn.Module):
    """Patch-based Transformer autoencoder trained to rebuild masked patches.

    The encoder learns window representations without labels; `embed()` gives
    a pooled vector per window for downstream probes.
    """

    def __init__(self, channels: int, length: int = 128, patch: int = 8,
                 hidden: int = 64, layers: int = 2, heads: int = 4):
        super().__init__()
        self.patch, self.n_patches = patch, length // patch
        self.proj = nn.Linear(patch * channels, hidden)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, hidden))
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, 0.1,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.decoder = nn.Linear(hidden, patch * channels)

    def patchify(self, x):
        b, t, c = x.shape
        return x.reshape(b, self.n_patches, self.patch * c)

    def forward(self, x, mask_ratio: float = 0.4):
        p = self.patchify(x)
        tokens = self.proj(p)
        mask = torch.rand(tokens.shape[:2], device=x.device) < mask_ratio
        tokens = torch.where(mask[..., None], self.mask_token.expand_as(tokens), tokens)
        recon = self.decoder(self.encoder(tokens + self.pos))
        loss = ((recon - p) ** 2).mean(-1)[mask].mean()
        return loss

    @torch.no_grad()
    def embed(self, x):
        h = self.encoder(self.proj(self.patchify(x)) + self.pos)
        # mean + std pooling: the spread over time separates static from dynamic activities
        return torch.cat([h.mean(1), h.std(1)], dim=1)
