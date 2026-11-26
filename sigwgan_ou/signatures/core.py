"""Differentiable signatures of piecewise-linear paths, using Chen's identity."""
from __future__ import annotations

import torch
from torch import nn


def _paths(x: torch.Tensor) -> None:
    if x.ndim != 3 or min(x.shape) < 1 or x.shape[1] < 2:
        raise ValueError("paths must have shape (batch, length>=2, channels), all nonempty")
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError("paths must contain finite floating-point values")


def _depth(depth: int) -> None:
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError("depth must be a positive integer")


def augment_paths(x: torch.Tensor, times: torch.Tensor | None = None, *,
                  basepoint: bool = True) -> torch.Tensor:
    """Add time first, then optionally prepend (t0, 0, ..., 0).

    Default times are evenly spaced on [0, 1]. No per-path centering is used.
    The initial spatial segment preserves absolute levels and random initial values.
    """
    _paths(x)
    if times is None:
        times = torch.linspace(0, 1, x.shape[1], device=x.device, dtype=x.dtype)
    else:
        times = torch.as_tensor(times, device=x.device, dtype=x.dtype)
    if (times.shape != (x.shape[1],) or not torch.isfinite(times).all()
            or not torch.all(times[1:] > times[:-1])):
        raise ValueError("times must be finite, strictly increasing, and match path length")
    t = times.view(1, -1, 1).expand(x.shape[0], -1, -1)
    out = torch.cat((t, x), dim=-1)
    if basepoint:
        start = torch.cat((t[:, :1], torch.zeros_like(x[:, :1])), dim=-1)
        out = torch.cat((start, out), dim=1)
    return out


def _tensor_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.unsqueeze(-1) * b.unsqueeze(-2)).flatten(1)


def signature(x: torch.Tensor, depth: int = 3) -> torch.Tensor:
    """Concatenate levels 1..depth, lexicographic word order within each level.

    Level zero (constant 1) is omitted. For each segment v its signature is
    (1, v, v⊗v/2!, ...); concatenate segments by the truncated tensor product.
    This computes the exact signature of the linear interpolation, up to rounding.
    Memory/features grow exponentially with channels and depth.
    """
    _paths(x)
    _depth(depth)
    n, _, channels = x.shape
    levels = [x.new_ones(n, 1)] + [x.new_zeros(n, channels**k) for k in range(1, depth+1)]
    for v in (x[:, 1:] - x[:, :-1]).unbind(1):
        segment = [x.new_ones(n, 1)]
        for k in range(1, depth+1):
            segment.append(_tensor_product(segment[-1], v) / k)
        next_levels = [levels[0]]
        for k in range(1, depth+1):
            level = _tensor_product(levels[0], segment[k])
            for j in range(1, k+1):
                level = level + _tensor_product(levels[j], segment[k-j])
            next_levels.append(level)
        levels = next_levels
    return torch.cat(levels[1:], dim=1)


class SigWassersteinLoss(nn.Module):
    """Paper Eq. (7): L2 distance between empirical expected signatures.

    Fit the fixed target on training paths only; forward accepts generator outputs.
    The target and time grid are buffers, saved in state_dict and moved by .to().
    Reconstruct with the same depth/basepoint options before loading a state_dict.
    """
    times: torch.Tensor
    target: torch.Tensor

    def __init__(self, real_paths: torch.Tensor, depth: int = 3, *,
                 times: torch.Tensor | None = None, basepoint: bool = True,
                 chunk_size: int = 512):
        super().__init__()
        _paths(real_paths)
        _depth(depth)
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        self.depth, self.basepoint = depth, basepoint
        self.path_shape = tuple(real_paths.shape[1:])
        grid = (torch.linspace(0, 1, real_paths.shape[1], device=real_paths.device,
                               dtype=real_paths.dtype) if times is None else
                torch.as_tensor(times, device=real_paths.device, dtype=real_paths.dtype))
        self.register_buffer("times", grid.detach().clone())
        with torch.no_grad():
            total = None
            for chunk in real_paths.split(chunk_size):
                features = self.features(chunk)
                value = features.sum(0)
                total = value if total is None else total + value
            assert total is not None  # _paths rejects empty batches.
            self.register_buffer("target", total / real_paths.shape[0])

    def features(self, paths: torch.Tensor) -> torch.Tensor:
        _paths(paths)
        if tuple(paths.shape[1:]) != self.path_shape:
            raise ValueError(f"expected path shape {self.path_shape}, got {tuple(paths.shape[1:])}")
        if paths.device != self.times.device or paths.dtype != self.times.dtype:
            raise ValueError("paths and loss must share dtype/device; use loss.to(...)")
        return signature(augment_paths(paths, self.times, basepoint=self.basepoint), self.depth)

    def forward(self, generated_paths: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(self.features(generated_paths).mean(0) - self.target)
