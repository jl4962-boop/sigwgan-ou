"""Training objective built on the Part 2 Sig-Wasserstein loss.

:class:`SigWObjective` wraps fitted :class:`~sigwgan_ou.signatures.SigWassersteinLoss`
modules (the Part 2 loss, which owns the augmentation and the training-set target)
and adds four training-only options. With the defaults it returns exactly the
Part 2 value, i.e. paper Eq. (7) evaluated on a mini-batch:

    || mean_i S(x_i) - E_train[S(X)] ||_2 .

Options
-------
``normalise=True``
    Multiply level-k signature terms by k! (target and generated alike) before
    taking the distance. This is the ``normalise_sig`` option of the authors'
    ``compute_expected_signature``; it re-weights the higher levels, which are
    otherwise O(1/k!) and contribute little to the L2 norm.
``estimator="unbiased"``
    The plug-in mini-batch value is biased: with m = E[S(fake)] and a batch of B,
    E||mean_i S_i - t||^2 = ||m - t||^2 + tr Cov[S] / B. The second term depends
    on the generator, so its gradient rewards a smaller signature variance (a
    systematic pull towards too-small path variance that vanishes only as B grows).
    The U-statistic

        U = ( ||sum_i d_i||^2 - sum_i ||d_i||^2 ) / (B (B - 1)),  d_i = S_i - t,

    is an unbiased estimate of ||m - t||^2 and has an unbiased gradient. It can be
    negative for a single batch. The authors' trainer contains this idea in
    commented-out form (product of two half-batch estimates).
``value_scale=c`` (``TrainConfig.value_std``)
    Multiply the path values by c before the signature (real and generated alike;
    time is not scaled) - the authors' ``Scale`` augmentation. Level-k terms scale
    like c^k, so c sets how strongly the k!-weighted high levels (high moments)
    dominate the distance. The generator still produces paths in original units.
``dyadic_levels=q``
    Add the Sig-W1 distances of all dyadic sub-windows (levels 0..q) as in the
    authors' ``SigWGANTrainerDyadicWindows``; ``q = 0`` is the single full-path
    loss of Part 2. See :class:`SigWObjective` and :func:`dyadic_windows`.

Fast signature
--------------
Part 2's ``signature`` folds the 51 segments in one by one (Chen's identity,
51 sequential steps). :func:`fast_signature` computes the same truncated
signature of the piecewise-linear path but combines segments pairwise in a
balanced tree (about log2(#segments) = 6 rounds), which cuts the number of
small GPU kernels per training step by roughly an order of magnitude. Both
use exactly the same tensor-product convention; ``tests/test_objective.py``
checks agreement with Part 2 to 1e-12 in float64.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ..signatures import SigWassersteinLoss, augment_paths
from ..signatures.core import _depth, _paths

ESTIMATORS = ("plugin", "unbiased")


def _outer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Tensor product on the last axis, same index order as Part 2 (``a`` index major)."""
    return (a.unsqueeze(-1) * b.unsqueeze(-2)).flatten(-2)


def fast_signature(x: torch.Tensor, depth: int = 3) -> torch.Tensor:
    """Truncated signature (levels 1..depth) of the linear interpolation of ``x``.

    Same output as :func:`sigwgan_ou.signatures.signature`: shape
    ``(batch, c + c^2 + ... + c^depth)``, lexicographic word order in each level.
    """
    _paths(x)
    _depth(depth)
    return _tree_signature(x, depth)


def _tree_signature(x: torch.Tensor, depth: int) -> torch.Tensor:
    """:func:`fast_signature` without input validation (no host-device syncs)."""
    inc = x[:, 1:] - x[:, :-1]  # (n, S, c)
    # Signature of each linear segment: level k = inc^{(x)k} / k!.
    levels = [inc]
    for k in range(2, depth + 1):
        levels.append(_outer(levels[-1], inc) / k)
    # Chen's identity, adjacent pairs combined in a balanced binary tree.
    while levels[0].shape[1] > 1:
        n_seg = levels[0].shape[1]
        carry = None
        if n_seg % 2:
            carry = [lv[:, -1:] for lv in levels]
            levels = [lv[:, :-1] for lv in levels]
        a = [lv[:, 0::2] for lv in levels]
        b = [lv[:, 1::2] for lv in levels]
        merged = []
        for k in range(1, depth + 1):
            out = a[k - 1] + b[k - 1]
            for j in range(1, k):
                out = out + _outer(a[j - 1], b[k - j - 1])
            merged.append(out)
        levels = merged if carry is None else [torch.cat(p, dim=1) for p in zip(merged, carry)]
    return torch.cat([lv[:, 0] for lv in levels], dim=-1)


def _augment(x: torch.Tensor, times: torch.Tensor, basepoint: bool) -> torch.Tensor:
    """Same output as Part 2 ``augment_paths(x, times, basepoint=...)``, without its checks."""
    t = times.view(1, -1, 1).expand(x.shape[0], -1, -1)
    out = torch.cat((t, x), dim=-1)
    if basepoint:
        start = torch.cat((t[:, :1], torch.zeros_like(x[:, :1])), dim=-1)
        out = torch.cat((start, out), dim=1)
    return out


def level_weights(channels: int, depth: int, normalise: bool, *, dtype=torch.float32, device=None):
    """Per-feature weights: k! for level-k terms if ``normalise`` else 1."""
    parts = [
        torch.full((channels**k,), float(math.factorial(k)) if normalise else 1.0, dtype=dtype, device=device)
        for k in range(1, depth + 1)
    ]
    return torch.cat(parts)


def dyadic_windows(length: int, levels: int) -> list[tuple[int, int]]:
    """Index windows ``[start, stop)`` of the authors' dyadic multi-scale Sig-W1.

    For j = 0..levels the path is cut into 2^j consecutive windows of
    ``length // 2^j`` points; every window after the first also includes the last
    point of the previous one (so no increment is lost) and the last window runs
    to the end. ``levels=0`` gives the single full window ``[(0, length)]``.
    Same rule as ``SigWGANTrainerDyadicWindows`` in the authors' repository.
    """
    if isinstance(levels, bool) or not isinstance(levels, int) or levels < 0:
        raise ValueError(f"levels must be a non-negative integer, got {levels!r}")
    out = []
    for j in range(levels + 1):
        n = 2**j
        size = length // n
        if size < 2:
            raise ValueError(f"path of length {length} is too short for {levels} dyadic levels")
        for i in range(n):
            start = max(0, i * size - 1)
            stop = (i + 1) * size if i < n - 1 else length
            out.append((start, stop))
    return out


class SigWObjective(nn.Module):
    """Mini-batch training objective built from fitted Part 2 losses.

    ``forward(fake)`` returns the value to minimise: the sum over windows of the
    plug-in Sig-W1 norm, or of the U-statistic estimate of its square
    (``estimator="unbiased"``). :meth:`plugin_value` always returns the plug-in
    sum (for logging). With one window covering the whole path (the default
    constructor call ``SigWObjective(criterion)``) and ``normalise=False`` this is
    exactly the Part 2 loss.

    Windows (``SigWObjective.from_paths(..., dyadic_levels=q)``): the authors'
    trainer ``SigWGANTrainerDyadicWindows`` adds the Sig-W1 distances of all
    dyadic sub-windows; each window is time-augmented on its own [0, 1] grid and
    only windows that start at t = 0 get the basepoint. Short windows make the
    loss sensitive to what happens over a few time steps, which the full-path
    signature (with time running over [0, 1]) barely resolves - e.g. whether X_0
    itself is random or the path starts at 0 and jumps in the first step.
    """

    weights: torch.Tensor

    def __init__(
        self,
        criteria: SigWassersteinLoss | list[SigWassersteinLoss],
        *,
        windows: list[tuple[int, int]] | None = None,
        normalise: bool = False,
        estimator: str = "plugin",
        fast: bool = True,
        value_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if not value_scale > 0:
            raise ValueError(f"value_scale must be > 0, got {value_scale}")
        if estimator not in ESTIMATORS:
            raise ValueError(f"estimator must be one of {ESTIMATORS}, got {estimator!r}")
        if isinstance(criteria, SigWassersteinLoss):
            criteria = [criteria]
        criteria = list(criteria)
        if windows is None:
            if len(criteria) != 1:
                raise ValueError("pass windows when giving more than one criterion")
            windows = [(0, criteria[0].path_shape[0])]
        if len(windows) != len(criteria):
            raise ValueError("need one window per criterion")
        depth = criteria[0].depth
        channels = criteria[0].path_shape[-1] + 1  # time channel added by augment_paths
        for c, (a, b) in zip(criteria, windows):
            if c.depth != depth or c.path_shape != (b - a, channels - 1):
                raise ValueError("criteria must share depth/channels and match their windows")
        self.criteria = nn.ModuleList(criteria)
        self.windows = [(int(a), int(b)) for a, b in windows]
        self.path_length = max(b for _, b in self.windows)
        self.normalise = bool(normalise)
        self.estimator = estimator
        self.fast = bool(fast)
        self.value_scale = float(value_scale)
        target = criteria[0].target
        self.register_buffer(
            "weights", level_weights(channels, depth, self.normalise, dtype=target.dtype, device=target.device)
        )
        if self.weights.numel() != target.numel():
            raise ValueError("signature size mismatch between objective and Part 2 loss")
        # Fast path: windows whose augmented lengths fall in the same power-of-two bucket are
        # padded (by repeating their last point, which adds zero increments and leaves the
        # signature unchanged) and pushed through one batched signature call.
        aug_len = [(b - a) + int(c.basepoint) for c, (a, b) in zip(criteria, self.windows)]
        buckets: dict[int, list[int]] = {}
        for i, n in enumerate(aug_len):
            buckets.setdefault(math.ceil(math.log2(n)), []).append(i)
        self._groups = [(idx, max(aug_len[i] for i in idx)) for _, idx in sorted(buckets.items())]

    @classmethod
    def from_paths(
        cls,
        real_paths: torch.Tensor,
        depth: int = 3,
        *,
        dyadic_levels: int = 0,
        normalise: bool = False,
        estimator: str = "plugin",
        fast: bool = True,
        value_scale: float = 1.0,
    ) -> "SigWObjective":
        """Fit one Part 2 loss per window on ``value_scale * real_paths`` (the training split)."""
        windows = dyadic_windows(real_paths.shape[1], dyadic_levels)
        scaled = real_paths * value_scale
        criteria = [SigWassersteinLoss(scaled[:, a:b], depth, basepoint=(a == 0)) for a, b in windows]
        return cls(criteria, windows=windows, normalise=normalise, estimator=estimator, fast=fast,
                   value_scale=value_scale)

    @property
    def depth(self) -> int:
        return self.criteria[0].depth

    @property
    def criterion(self) -> SigWassersteinLoss:
        """The full-path Part 2 loss (first window)."""
        return self.criteria[0]

    def _features(self, crit: SigWassersteinLoss, paths: torch.Tensor) -> torch.Tensor:
        if not self.fast:
            return crit.features(paths)
        if tuple(paths.shape[1:]) != crit.path_shape:
            raise ValueError(f"expected path shape {crit.path_shape}, got {tuple(paths.shape[1:])}")
        if paths.device != crit.times.device or paths.dtype != crit.times.dtype:
            raise ValueError("paths and objective must share dtype/device; use objective.to(...)")
        return fast_signature(augment_paths(paths, crit.times, basepoint=crit.basepoint), crit.depth)

    def features(self, paths: torch.Tensor) -> torch.Tensor:
        """Raw signature features of the first (full-path) window of ``value_scale * paths``."""
        return self._features(self.criteria[0], paths * self.value_scale)

    def _check(self, paths: torch.Tensor) -> None:
        crit = self.criteria[0]
        if paths.ndim != 3 or paths.shape[1] != self.path_length or paths.shape[2] != crit.path_shape[1]:
            raise ValueError(f"expected paths of shape (batch, {self.path_length}, {crit.path_shape[1]}), "
                             f"got {tuple(paths.shape)}")
        if paths.device != crit.times.device or paths.dtype != crit.times.dtype:
            raise ValueError("paths and objective must share dtype/device; use objective.to(...)")

    def _weighted_diffs(self, paths: torch.Tensor):
        """Yield ``(n_windows_in_group, batch, n_features)`` tensors of w * (S(window) - target)."""
        self._check(paths)
        if self.value_scale != 1.0:
            paths = paths * self.value_scale
        if not self.fast:
            for crit, (a, b) in zip(self.criteria, self.windows):
                yield ((self._features(crit, paths[:, a:b]) - crit.target) * self.weights).unsqueeze(0)
            return
        batch = paths.shape[0]
        for idx, length in self._groups:
            parts, targets = [], []
            for i in idx:
                crit = self.criteria[i]
                a, b = self.windows[i]
                x = _augment(paths[:, a:b], crit.times, crit.basepoint)
                if x.shape[1] < length:
                    x = torch.cat((x, x[:, -1:].expand(-1, length - x.shape[1], -1)), dim=1)
                parts.append(x)
                targets.append(crit.target)
            sig = _tree_signature(torch.cat(parts), self.depth).view(len(idx), batch, -1)
            yield (sig - torch.stack(targets).unsqueeze(1)) * self.weights

    def plugin_value(self, paths: torch.Tensor) -> torch.Tensor:
        """Sum over windows of || w * (mean S(window) - target) ||_2 (paper Eq. 7 for one window)."""
        return sum(torch.linalg.vector_norm(d.mean(1), dim=-1).sum() for d in self._weighted_diffs(paths))

    def forward(self, paths: torch.Tensor) -> torch.Tensor:
        if self.estimator == "plugin":
            return self.plugin_value(paths)
        b = paths.shape[0]
        if b < 2:
            raise ValueError("the unbiased estimator needs a batch of at least 2 paths")
        total_loss = 0
        for d in self._weighted_diffs(paths):
            total = d.sum(1)  # (windows, features)
            total_loss = total_loss + ((total.pow(2).sum() - d.pow(2).sum()) / (b * (b - 1)))
        return total_loss
