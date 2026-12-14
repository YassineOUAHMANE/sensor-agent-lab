import random

import numpy as np
import pytest
import torch

from sensor_agent_lab import tools
from sensor_agent_lab.agent import SEARCH_SPACE, mutate
from sensor_agent_lab.drift import DynamicThreshold, psi
from sensor_agent_lab.models import BACKENDS, MaskedAutoencoder, build_forecaster
from sensor_agent_lab.train import error_kpis, naive_kpis


@pytest.fixture
def windows():
    rng = np.random.default_rng(0)
    t = np.arange(128) / 50
    sine = np.sin(2 * np.pi * 2.0 * t)[None, :, None]  # 2 Hz
    return (sine + 0.05 * rng.standard_normal((20, 128, 9))).astype(np.float32)


def test_validate_flags_nan_and_dead_channel(windows):
    assert tools.validate(windows)["ok"]
    bad = windows.copy()
    bad[0, 0, 0] = np.nan
    bad[..., 4] = 0.0
    rep = tools.validate(bad)
    assert not rep["ok"] and rep["nan_count"] == 1 and rep["flat_channels"] == ["body_gyro_y"]


def test_features_find_dominant_frequency(windows):
    feats = tools.extract_features(windows)
    assert feats.shape == (20, 63)
    dominant = feats[:, -9:]
    assert np.allclose(dominant, 2.0, atol=0.4)


def test_chunk_shapes(windows):
    past, future = tools.chunk(windows, context=64, horizon=16, stride=16)
    assert past.shape == (20 * 4, 64, 9) and future.shape == (20 * 4, 16, 9)
    np.testing.assert_array_equal(past[0, -1], windows[0, 63])
    np.testing.assert_array_equal(future[0, 0], windows[0, 64])


@pytest.mark.parametrize("arch", sorted(BACKENDS))
def test_forecaster_output_shape(arch):
    model = build_forecaster({"arch": arch, "hidden": 32, "layers": 2, "dropout": 0.0}, 9, 64, 16)
    assert model(torch.zeros(3, 64, 9)).shape == (3, 16, 9)


def test_masked_autoencoder_loss_and_embedding(windows):
    mae = MaskedAutoencoder(9)
    loss = mae(torch.from_numpy(windows))
    assert loss.item() > 0
    assert mae.embed(torch.from_numpy(windows)).shape == (20, 128)


def test_mutate_stays_in_search_space():
    rng = random.Random(0)
    cfg = {"arch": "cnn", "hidden": 64, "layers": 2, "dropout": 0.1, "lr": 1e-3}
    for _ in range(50):
        child = mutate(cfg, rng)
        assert child != cfg
        assert all(child[k] in v for k, v in SEARCH_SPACE.items())


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    assert psi(ref, rng.normal(size=5000)) < 0.02
    assert psi(ref, rng.normal(1.0, 1.0, size=5000)) > 0.25


def test_dynamic_threshold_adapts_then_fires():
    thr = DynamicThreshold(k=4.0, min_history=3)
    for v in [1.00, 1.02, 0.98, 1.01]:
        assert not thr.check(v)
    assert thr.check(1.5)
    assert len(thr.history) == 4  # decayed values do not pollute the baseline


def test_kpis_and_persistence_baseline(windows):
    past, future = tools.chunk(windows)
    assert error_kpis(future, future) == {"rmse": 0.0, "mae": 0.0}
    assert naive_kpis(past, future)["rmse"] > 0
