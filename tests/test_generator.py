"""Tests for the Part 3 LSTM generator."""

import pytest
import torch

from sigwgan_ou.models import GeneratorConfig, LSTMGenerator
from sigwgan_ou.signatures import SigWassersteinLoss


def test_output_shape_dtype_and_random_start():
    torch.manual_seed(0)
    g = LSTMGenerator()
    noise = g.sample_noise(64)
    assert noise.shape == (64, 51, 5)
    x = g(noise)
    assert x.shape == (64, 51, 1) and x.dtype == torch.float32
    assert torch.isfinite(x).all()
    # The first value must vary across paths (OU data start from the stationary law).
    assert x[:, 0, 0].std() > 0


@pytest.mark.parametrize("noise_type", ["iid", "brownian"])
def test_noise_types(noise_type):
    torch.manual_seed(1)
    g = LSTMGenerator(noise_type=noise_type, hidden_dim=8, num_layers=1)
    noise = torch.randn(4, 51, 5)
    inp = g.lstm_inputs(noise)
    if noise_type == "iid":
        assert torch.equal(inp, noise)
    else:
        assert torch.equal(inp[:, 0], torch.zeros(4, 5))
        torch.testing.assert_close(inp[:, 1:] - inp[:, :-1], 0.1 * noise[:, 1:])
    x = g(noise)
    assert x[:, 0, 0].std() > 0  # random start also with the random-walk input (via h0)


def test_noise_shape_is_checked():
    g = LSTMGenerator(hidden_dim=8)
    with pytest.raises(ValueError):
        g(torch.randn(3, 50, 5))
    with pytest.raises(ValueError):
        g(torch.randn(3, 51, 4))


@pytest.mark.parametrize("bad", [{"noise_dim": 0}, {"hidden_dim": 1.5}, {"seq_len": 1},
                                 {"noise_type": "levy"}, {"num_layers": True}])
def test_config_validation(bad):
    with pytest.raises(ValueError):
        GeneratorConfig(**bad)


def test_sample_is_seeded_and_restores_mode():
    torch.manual_seed(2)
    g = LSTMGenerator(hidden_dim=8)
    a = g.sample(100, seed=5, chunk_size=30)
    b = g.sample(100, seed=5, chunk_size=30)
    c = g.sample(100, seed=6, chunk_size=30)
    assert a.shape == (100, 51, 1) and not a.requires_grad
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert g.training


def test_gradient_reaches_every_parameter_through_part2_loss():
    torch.manual_seed(3)
    g = LSTMGenerator(hidden_dim=16)
    real = torch.randn(32, 51, 1) * 0.3
    loss = SigWassersteinLoss(real, depth=3)(g(g.sample_noise(16)))
    loss.backward()
    for name, p in g.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_overrides_and_state_dict_roundtrip():
    g = LSTMGenerator(GeneratorConfig(hidden_dim=8), noise_type="brownian")
    assert g.config.hidden_dim == 8 and g.config.noise_type == "brownian"
    h = LSTMGenerator(GeneratorConfig(**g.config.to_dict()))
    h.load_state_dict(g.state_dict())
    noise = torch.randn(3, 51, 5)
    torch.testing.assert_close(g(noise), h(noise))
