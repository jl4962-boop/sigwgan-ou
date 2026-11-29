"""Tests for the Part 3 training objective (fast signature, normalisation, estimators)."""

import itertools
import math

import pytest
import torch

from sigwgan_ou.signatures import SigWassersteinLoss, augment_paths, signature
from sigwgan_ou.training import SigWObjective, fast_signature, level_weights


@pytest.mark.parametrize("length,channels,depth",
                         list(itertools.product([2, 3, 6, 7, 52], [1, 2, 3], [1, 2, 3, 4, 5])))
def test_fast_signature_matches_part2(length, channels, depth):
    if channels == 3 and depth == 5:
        pytest.skip("large feature size, covered by smaller cases")
    g = torch.Generator().manual_seed(length * 100 + channels * 10 + depth)
    x = torch.randn(4, length, channels, generator=g, dtype=torch.double)
    torch.testing.assert_close(fast_signature(x, depth), signature(x, depth), rtol=1e-12, atol=1e-12)


def test_fast_signature_gradients_match_part2():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, 9, 2, generator=g, dtype=torch.double, requires_grad=True)
    w = torch.randn(2 + 4 + 8 + 16, generator=g, dtype=torch.double)
    (ga,) = torch.autograd.grad((fast_signature(x, 4) * w).sum(), x)
    (gb,) = torch.autograd.grad((signature(x, 4) * w).sum(), x)
    torch.testing.assert_close(ga, gb, rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(lambda y: fast_signature(y, 3), (x,))


def _real_fake(seed=0, n_real=40, n_fake=16):
    g = torch.Generator().manual_seed(seed)
    real = 0.4 * torch.randn(n_real, 51, 1, generator=g, dtype=torch.double).cumsum(1) / 7
    fake = 0.5 * torch.randn(n_fake, 51, 1, generator=g, dtype=torch.double).cumsum(1) / 7
    return real, fake


@pytest.mark.parametrize("fast", [True, False])
def test_default_objective_equals_part2_loss(fast):
    real, fake = _real_fake()
    crit = SigWassersteinLoss(real, depth=3)
    obj = SigWObjective(crit, fast=fast)
    fake.requires_grad_(True)
    a = obj(fake)
    b = crit(fake)
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-14)
    (ga,) = torch.autograd.grad(a, fake)
    (gb,) = torch.autograd.grad(b, fake)
    torch.testing.assert_close(ga, gb, rtol=1e-10, atol=1e-14)
    torch.testing.assert_close(obj.plugin_value(fake), b)


def test_level_weights():
    w = level_weights(2, 4, True, dtype=torch.double)
    expected = torch.tensor([1.] * 2 + [2.] * 4 + [6.] * 8 + [24.] * 16, dtype=torch.double)
    assert torch.equal(w, expected)
    assert torch.equal(level_weights(2, 3, False), torch.ones(14))


def test_normalised_value():
    real, fake = _real_fake(1)
    crit = SigWassersteinLoss(real, depth=4)
    obj = SigWObjective(crit, normalise=True)
    feats = signature(augment_paths(fake), 4)
    w = level_weights(2, 4, True, dtype=torch.double)
    expected = ((feats.mean(0) - crit.target) * w).norm()
    torch.testing.assert_close(obj(fake), expected)


def test_unbiased_estimator_is_pairwise_mean():
    real, fake = _real_fake(2, n_fake=7)
    crit = SigWassersteinLoss(real, depth=3)
    obj = SigWObjective(crit, estimator="unbiased")
    d = signature(augment_paths(fake), 3) - crit.target
    pairs = [d[i].dot(d[j]) for i in range(7) for j in range(7) if i != j]
    torch.testing.assert_close(obj(fake), torch.stack(pairs).mean())
    with pytest.raises(ValueError):
        obj(fake[:1])


def test_unbiased_estimator_removes_batch_size_bias():
    # For B = 2, 8, 64 the plug-in squared value has mean ||m - t||^2 + trCov/B,
    # while the U-statistic has mean ||m - t||^2 for every B.
    torch.manual_seed(4)
    real = 0.3 * torch.randn(2000, 51, 1, dtype=torch.double).cumsum(1) / 7
    crit = SigWassersteinLoss(real, depth=2)
    pool = 0.35 * torch.randn(8192, 51, 1, dtype=torch.double).cumsum(1) / 7
    feats = signature(augment_paths(pool), 2)
    exact = (feats.mean(0) - crit.target).pow(2).sum().item()
    tr_cov = feats.var(0).sum().item()
    plug = SigWObjective(crit)
    unb = SigWObjective(crit, estimator="unbiased")
    for b in (2, 8, 64):
        batches = pool.view(-1, b, 51, 1)
        u = torch.stack([unb(x) for x in batches]).mean().item()
        p2 = torch.stack([plug(x) ** 2 for x in batches]).mean().item()
        se = math.sqrt(tr_cov) * math.sqrt(exact + tr_cov / b) / math.sqrt(len(batches)) * 4 + 1e-12
        assert abs(u - exact) < se + 0.02 * exact
        assert p2 - exact > 0.5 * tr_cov / b  # plug-in is biased upwards


def test_dtype_device_checks():
    real, fake = _real_fake()
    obj = SigWObjective(SigWassersteinLoss(real))
    with pytest.raises(ValueError):
        obj(fake.float())
    with pytest.raises(ValueError):
        obj(fake[:, :50])
    with pytest.raises(ValueError):
        SigWObjective(SigWassersteinLoss(real), estimator="mean")
    obj32 = SigWObjective(SigWassersteinLoss(real.float()))
    assert obj32(fake.float()).dtype == torch.float32


def test_dyadic_windows_match_authors_rule():
    from sigwgan_ou.training import dyadic_windows
    assert dyadic_windows(51, 0) == [(0, 51)]
    assert dyadic_windows(51, 1) == [(0, 51), (0, 25), (24, 51)]
    w = dyadic_windows(51, 3)
    assert len(w) == 1 + 2 + 4 + 8
    assert w[-8:] == [(0, 6), (5, 12), (11, 18), (17, 24), (23, 30), (29, 36), (35, 42), (41, 51)]
    for j in range(4):  # windows of each level tile the grid, sharing one point at each join
        level = w[2**j - 1: 2**(j + 1) - 1]
        assert level[0][0] == 0 and level[-1][1] == 51
        assert all(b[0] == a[1] - 1 for a, b in zip(level, level[1:])) or j == 0
    with pytest.raises(ValueError):
        dyadic_windows(51, 5)  # windows of 1 point
    with pytest.raises(ValueError):
        dyadic_windows(51, -1)


@pytest.mark.parametrize("estimator", ["plugin", "unbiased"])
def test_dyadic_objective_is_sum_of_part2_window_losses(estimator):
    from sigwgan_ou.training import dyadic_windows
    real, fake = _real_fake(5, n_fake=9)
    obj = SigWObjective.from_paths(real, 3, dyadic_levels=2, estimator=estimator)
    expected = 0
    for a, b in dyadic_windows(51, 2):
        crit = SigWassersteinLoss(real[:, a:b], 3, basepoint=(a == 0))
        assert crit.basepoint == (a == 0)
        if estimator == "plugin":
            expected = expected + crit(fake[:, a:b])
        else:
            d = signature(augment_paths(fake[:, a:b], basepoint=(a == 0)), 3) - crit.target
            n = d.shape[0]
            expected = expected + (d.sum(0).dot(d.sum(0)) - d.pow(2).sum()) / (n * (n - 1))
    torch.testing.assert_close(obj(fake), expected)
    assert len(obj.criteria) == 7
    fake.requires_grad_(True)
    obj(fake).backward()
    assert torch.isfinite(fake.grad).all() and fake.grad.abs().sum() > 0


def test_single_window_from_paths_equals_part2():
    real, fake = _real_fake(6)
    obj = SigWObjective.from_paths(real, 4)
    torch.testing.assert_close(obj(fake), SigWassersteinLoss(real, 4)(fake))
    with pytest.raises(ValueError):
        obj(fake[:, :40])


def test_value_scale_equals_part2_loss_on_scaled_paths():
    real, fake = _real_fake(7)
    c = 0.45
    obj = SigWObjective.from_paths(real, 4, dyadic_levels=1, normalise=True, value_scale=c)
    ref = SigWObjective.from_paths(real * c, 4, dyadic_levels=1, normalise=True)
    torch.testing.assert_close(obj(fake), ref(fake * c))
    torch.testing.assert_close(obj.features(fake), SigWassersteinLoss(real * c, 4).features(fake * c))
    plain = SigWObjective.from_paths(real, 3, value_scale=c)
    torch.testing.assert_close(plain(fake), SigWassersteinLoss(real * c, 3)(fake * c))
    with pytest.raises(ValueError):
        SigWObjective.from_paths(real, 3, value_scale=0.0)
