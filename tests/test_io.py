"""Tests for dataset generation and I/O."""

import pytest
import torch

from sigwgan_ou.data.generate import SPLIT_SEEDS, SPLIT_SIZES, generate_ou_dataset, generate_split
from sigwgan_ou.data.io import load_all, load_meta, load_split, save_split, tensor_sha256
from sigwgan_ou.data.ou import OU_CONFIGS, simulate_ou


def test_design_sizes_and_seeds():
    assert SPLIT_SIZES == {"train": 10_000, "val": 2_000, "test": 2_000}
    assert SPLIT_SEEDS == {"train": 0, "val": 1, "test": 2}


def test_save_load_roundtrip(tmp_path):
    x = simulate_ou(4, OU_CONFIGS["main"], seed=0)
    save_split(x, "main", "val", root=tmp_path)
    y = load_split("main", "val", root=tmp_path)
    assert torch.equal(x, y)
    with pytest.raises(ValueError):
        save_split(x, "main", "holdout", root=tmp_path)


def test_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="generate_ou_data"):
        load_split("main", "train", root=tmp_path)


@pytest.mark.parametrize("config", ["main", "slow"])
def test_generate_dataset(tmp_path, config):
    meta = generate_ou_dataset(config, root=tmp_path)
    data = load_all(config, root=tmp_path)
    for split, n in SPLIT_SIZES.items():
        x = data[split]
        assert x.shape == (n, 51, 1)
        assert x.dtype == torch.float32
        assert torch.isfinite(x).all()
        assert meta["splits"][split]["sha256"] == tensor_sha256(x)
        assert meta["splits"][split]["seed"] == SPLIT_SEEDS[split]
    assert load_meta(config, root=tmp_path) == meta
    assert meta["params"] == OU_CONFIGS[config].to_dict()
    assert meta["grid"]["length"] == 51
    # splits are different draws
    assert not torch.allclose(data["val"], data["test"])


def test_generation_is_deterministic():
    a = generate_split(OU_CONFIGS["main"], "val")
    b = generate_split(OU_CONFIGS["main"], "val")
    assert tensor_sha256(a) == tensor_sha256(b)


def test_common_random_numbers_across_configs():
    """main and slow use the same seeds: identical standardised starting values."""
    m = generate_split(OU_CONFIGS["main"], "test")[:, 0, 0] / OU_CONFIGS["main"].stationary_std
    s = generate_split(OU_CONFIGS["slow"], "test")[:, 0, 0] / OU_CONFIGS["slow"].stationary_std
    assert torch.allclose(m, s, atol=1e-5)
