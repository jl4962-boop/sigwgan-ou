import math

import pytest
import torch

from sigwgan_ou.signatures import SigWassersteinLoss, augment_paths, signature


def test_one_dimensional_signature_is_endpoint_powers():
    x = torch.tensor([[[2.], [5.], [-1.], [4.]]], dtype=torch.double)
    expected = torch.tensor([[2.**k/math.factorial(k) for k in range(1, 5)]], dtype=torch.double)
    torch.testing.assert_close(signature(x, 4), expected)


def test_ordered_axes_and_linear_subdivision():
    x = torch.tensor([[[0., 0.], [1., 0.], [1., 1.]]], dtype=torch.double)
    # xx=1/2, xy=1, yx=0, yy=1/2: detects tensor ordering and path direction.
    torch.testing.assert_close(signature(x, 2), torch.tensor([[1., 1., .5, 1., 0., .5]], dtype=torch.double))
    refined = torch.stack((x[:, 0], (x[:, 0]+x[:, 1])/2, x[:, 1], x[:, 2]), dim=1)
    torch.testing.assert_close(signature(x, 4), signature(refined, 4))


def test_basepoint_retains_random_initial_level():
    x = torch.tensor([[[1.], [2.], [1.]], [[3.], [4.], [3.]]])
    without = signature(augment_paths(x, basepoint=False))
    torch.testing.assert_close(without[0], without[1])
    with_base = signature(augment_paths(x))
    assert not torch.allclose(with_base[0], with_base[1])


def test_gradcheck_signature_and_loss():
    torch.manual_seed(12)
    real = torch.randn(3, 4, 1, dtype=torch.double)
    fake = torch.randn(2, 4, 1, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: signature(augment_paths(x), 3), (fake,))
    loss = SigWassersteinLoss(real, depth=3)
    assert torch.autograd.gradcheck(loss, (fake,))


def test_target_chunks_and_exact_formula():
    torch.manual_seed(3)
    real = torch.randn(7, 5, 1, dtype=torch.double, requires_grad=True)
    fake = torch.randn(4, 5, 1, dtype=torch.double)
    loss = SigWassersteinLoss(real, chunk_size=3)
    expected = signature(augment_paths(real), 3).mean(0)
    torch.testing.assert_close(loss.target, expected)
    torch.testing.assert_close(loss(fake), (signature(augment_paths(fake), 3).mean(0)-expected).norm())
    assert not loss.target.requires_grad
    assert loss(real).item() < 1e-12
    loss(real).backward()
    assert torch.isfinite(real.grad).all()


def test_gradient_reaches_lstm_parameters():
    torch.manual_seed(5)
    lstm = torch.nn.LSTM(2, 4, batch_first=True).double()
    head = torch.nn.Linear(4, 1).double()
    real = torch.randn(8, 5, 1, dtype=torch.double)
    fake = head(lstm(torch.randn(8, 5, 2, dtype=torch.double))[0])
    SigWassersteinLoss(real)(fake).backward()
    for p in list(lstm.parameters()) + list(head.parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0


@pytest.mark.parametrize('depth', [0, -1, True, 1.5])
def test_bad_depth(depth):
    with pytest.raises(ValueError):
        signature(torch.zeros(2, 4, 1), depth)


def test_bad_inputs_and_grid():
    with pytest.raises(ValueError):
        signature(torch.zeros(2, 1, 1))
    with pytest.raises(ValueError):
        augment_paths(torch.zeros(2, 3, 1), torch.tensor([0., 1., .5]))
    with pytest.raises(ValueError):
        signature(torch.full((2, 3, 1), float('nan')))
    loss = SigWassersteinLoss(torch.zeros(2, 3, 1))
    with pytest.raises(ValueError):
        loss(torch.zeros(2, 4, 1))


def test_exact_zero_loss_has_finite_zero_gradient_and_buffer_roundtrip():
    real = torch.zeros(2, 3, 1, dtype=torch.double)
    criterion = SigWassersteinLoss(real)
    fake = real.clone().requires_grad_()
    value = criterion(fake)
    assert value.item() == 0
    value.backward()
    torch.testing.assert_close(fake.grad, torch.zeros_like(fake))
    restored = SigWassersteinLoss(torch.ones_like(real))
    restored.load_state_dict(criterion.state_dict())
    torch.testing.assert_close(restored(fake), value)
    restored.float()
    assert restored.target.dtype == restored.times.dtype == torch.float32
