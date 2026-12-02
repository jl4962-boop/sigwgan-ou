"""Tests for the Part 3 validation metrics, training loop and checkpoints."""

import json

import numpy as np
import pytest
import torch
from scipy.stats import wasserstein_distance

from sigwgan_ou.data.generate import generate_ou_dataset
from sigwgan_ou.data.io import load_split
from sigwgan_ou.data.ou import OU_CONFIGS, simulate_ou
from sigwgan_ou.models import GeneratorConfig
from sigwgan_ou.training import (TrainConfig, ValidationMonitor, correlation_mae, load_generator,
                                 marginal_w1, train)


def test_marginal_w1_matches_scipy():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(301, 5, 1, generator=g)
    b = 1.3 * torch.randn(117, 5, 1, generator=g) + 0.2
    ours = marginal_w1(a, b)
    ref = [wasserstein_distance(a[:, t, 0].numpy(), b[:, t, 0].numpy()) for t in range(5)]
    np.testing.assert_allclose(ours.numpy(), ref, rtol=1e-9, atol=1e-12)
    assert marginal_w1(a, a).abs().max() == 0


def test_correlation_mae():
    x = simulate_ou(500, OU_CONFIGS["main"], seed=0)
    assert correlation_mae(x, x).item() == pytest.approx(0.0, abs=1e-12)
    y = simulate_ou(500, OU_CONFIGS["slow"], seed=1)
    assert correlation_mae(x, y).item() > 0.05


def test_validation_monitor_floor_ratio():
    train_x = simulate_ou(3000, OU_CONFIGS["main"], seed=0)
    val_x = simulate_ou(1000, OU_CONFIGS["main"], seed=1)
    mon = ValidationMonitor(train_x, val_x, dt=0.02)
    assert all(v > 0 for v in mon.floors.values())
    same = mon(train_x)
    assert same["marginal_w1_ratio"] == pytest.approx(1.0) and same["score"] == pytest.approx(1.0)
    worse = mon(simulate_ou(3000, OU_CONFIGS["slow"], seed=2))
    assert worse["score"] > 3
    assert abs(same["ar1_theta"] - 1.0) < 0.2


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("ou")
    generate_ou_dataset("main", root=root)
    return root


def _tiny_cfg(root, **kw):
    base = dict(data_config="main", data_root=str(root), depth=3, normalise=False, dyadic_levels=0,
                batch_size=32, n_steps=6,
                eval_every=3, n_eval=256, device="cpu", seed=0,
                generator=GeneratorConfig(hidden_dim=8, num_layers=1, noise_dim=3))
    base.update(kw)
    return TrainConfig(**base)


@pytest.mark.parametrize("kw", [{}, {"estimator": "unbiased", "normalise": True, "depth": 4},
                                {"dyadic_levels": 2, "normalise": True, "value_std": 0.3},
                                {"generator": GeneratorConfig(hidden_dim=8, noise_type="brownian"),
                                 "grad_clip": 1.0}])
def test_train_writes_checkpoints_and_history(tmp_path, data_root, kw):
    cfg = _tiny_cfg(data_root, **kw)
    res = train(cfg, tmp_path, verbose=False)
    hist = json.loads((tmp_path / "history.json").read_text())
    assert [h["step"] for h in hist["history"]] == [0, 3, 6]
    s = hist["summary"]
    assert s["best_step"] in (3, 6) and s["train_target_check"]
    assert TrainConfig.from_dict(s["config"]) == cfg
    model, ckpt = load_generator(tmp_path / "final.pt")
    noise = model.sample_noise(5)
    torch.testing.assert_close(model(noise), res["model"].cpu()(noise))
    best, best_ckpt = load_generator(tmp_path / "best.pt")
    assert best_ckpt["step"] == s["best_step"]
    assert best_ckpt["val_metrics"]["score"] == pytest.approx(s["best"]["score"])


def test_training_is_reproducible_on_cpu(tmp_path, data_root):
    a = train(_tiny_cfg(data_root), None, verbose=False)["history"]
    b = train(_tiny_cfg(data_root), None, verbose=False)["history"]
    assert [h["score"] for h in a] == [h["score"] for h in b]
    c = train(_tiny_cfg(data_root, seed=1), None, verbose=False)["history"]
    assert [h["score"] for h in a] != [h["score"] for h in c]


def test_short_training_reduces_loss(data_root):
    cfg = _tiny_cfg(data_root, n_steps=150, eval_every=50, batch_size=128, lr=5e-3,
                    generator=GeneratorConfig(hidden_dim=16, num_layers=1))
    hist = train(cfg, None, verbose=False)["history"]
    # Batch values are noisy (B = 128 gives a noise floor of about 0.05), so only require a decrease;
    # the large-sample validation Sig-W1 must at least halve from the untrained generator.
    assert hist[-1]["train_sigw1_plugin"] < hist[1]["train_sigw1_plugin"]
    assert hist[-1]["sigw1_val_d3"] < 0.5 * hist[0]["sigw1_val_d3"]


def test_config_roundtrip_and_validation(data_root):
    cfg = _tiny_cfg(data_root)
    assert TrainConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    with pytest.raises(ValueError):
        TrainConfig.from_dict({**cfg.to_dict(), "momentum": 0.9})
    with pytest.raises(ValueError):
        TrainConfig(estimator="median")
    with pytest.raises(ValueError):
        TrainConfig(n_steps=0)
    assert load_split("main", "val", root=data_root).shape == (2000, 51, 1)
