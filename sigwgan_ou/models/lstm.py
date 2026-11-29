"""LSTM generator that maps Gaussian noise sequences to paths of shape (batch, L, 1).

Architecture (adapted from the authors' ``LSTMGenerator`` in
https://github.com/SigCGANs/Sig-Wasserstein-GANs, ``lib/networks/generators.py``):

* input: a standard-normal tensor ``noise`` of shape ``(batch, L, noise_dim)``;
* the LSTM input sequence is either the noise itself (``noise_type="iid"``,
  one fresh innovation per time step) or, as in the authors' code, a scaled
  random walk ``cumsum(0.1 * noise)`` whose first point is zero
  (``noise_type="brownian"``);
* the initial hidden state is ``h0 = MLP(noise[:, 0])`` (the authors' option
  ``init_fixed=False``), so the first output value is random. This is needed
  because the OU data start from the stationary law N(mu, sigma^2/(2 theta)),
  not from a fixed point (Part 1 hand-off, section 5); ``c0`` is zero;
* a linear read-out maps each hidden state to the path value at that time.

The generator outputs path *levels* (not increments), float32, one value per
grid point, so ``generator(noise)`` can be passed directly to the Part 2 loss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

NOISE_TYPES = ("iid", "brownian")
BROWNIAN_NOISE_SCALE = 0.1  # value used in the authors' LSTMGenerator


@dataclass(frozen=True)
class GeneratorConfig:
    """Hyperparameters of :class:`LSTMGenerator` (saved inside checkpoints)."""

    noise_dim: int = 5
    hidden_dim: int = 50
    num_layers: int = 2
    output_dim: int = 1
    seq_len: int = 51
    noise_type: str = "iid"

    def __post_init__(self) -> None:
        for name in ("noise_dim", "hidden_dim", "num_layers", "output_dim", "seq_len"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.seq_len < 2:
            raise ValueError("seq_len must be at least 2")
        if self.noise_type not in NOISE_TYPES:
            raise ValueError(f"noise_type must be one of {NOISE_TYPES}, got {self.noise_type!r}")

    def to_dict(self) -> dict:
        return asdict(self)


class LSTMGenerator(nn.Module):
    """Noise ``(batch, L, noise_dim)`` -> paths ``(batch, L, output_dim)``."""

    def __init__(self, config: GeneratorConfig | None = None, **overrides) -> None:
        super().__init__()
        if config is None:
            config = GeneratorConfig(**overrides)
        elif overrides:
            config = GeneratorConfig(**{**config.to_dict(), **overrides})
        self.config = config
        c = config
        self.init_net = nn.Sequential(
            nn.Linear(c.noise_dim, c.hidden_dim),
            nn.ReLU(),
            nn.Linear(c.hidden_dim, c.hidden_dim),
            nn.ReLU(),
            nn.Linear(c.hidden_dim, c.num_layers * c.hidden_dim),
            nn.Tanh(),  # h0 must lie in [-1, 1] like every LSTM hidden state
        )
        self.lstm = nn.LSTM(c.noise_dim, c.hidden_dim, num_layers=c.num_layers, batch_first=True)
        self.head = nn.Linear(c.hidden_dim, c.output_dim)

    def sample_noise(
        self,
        n: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Standard-normal noise of shape ``(n, seq_len, noise_dim)``."""
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        if device is None:
            device = self.head.weight.device
        c = self.config
        return torch.randn(n, c.seq_len, c.noise_dim, generator=generator, device=device, dtype=dtype)

    def lstm_inputs(self, noise: torch.Tensor) -> torch.Tensor:
        if self.config.noise_type == "iid":
            return noise
        steps = BROWNIAN_NOISE_SCALE * noise
        steps = torch.cat((torch.zeros_like(steps[:, :1]), steps[:, 1:]), dim=1)
        return steps.cumsum(dim=1)

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        c = self.config
        if noise.ndim != 3 or noise.shape[1:] != (c.seq_len, c.noise_dim):
            raise ValueError(
                f"noise must have shape (batch, {c.seq_len}, {c.noise_dim}), got {tuple(noise.shape)}"
            )
        batch = noise.shape[0]
        h0 = self.init_net(noise[:, 0]).view(batch, c.num_layers, c.hidden_dim)
        h0 = h0.transpose(0, 1).contiguous()
        c0 = torch.zeros_like(h0)
        hidden, _ = self.lstm(self.lstm_inputs(noise), (h0, c0))
        return self.head(hidden)

    @torch.no_grad()
    def sample(
        self,
        n: int,
        *,
        seed: int | None = None,
        device: torch.device | str | None = None,
        chunk_size: int = 10_000,
    ) -> torch.Tensor:
        """Generate ``n`` paths without gradients, in chunks, on ``device``.

        ``seed`` seeds a dedicated ``torch.Generator`` on ``device`` (CPU and CUDA
        streams differ). The model is put in eval mode for the call and its
        previous mode is restored afterwards (it has no dropout or batch-norm,
        so this only matters for code that subclasses it).
        """
        if device is None:
            device = self.head.weight.device
        device = torch.device(device)
        gen = None
        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed))
        was_training = self.training
        self.eval()
        try:
            chunks = []
            remaining = n
            while remaining > 0:
                m = min(chunk_size, remaining)
                chunks.append(self(self.sample_noise(m, generator=gen, device=device)))
                remaining -= m
            return torch.cat(chunks)
        finally:
            self.train(was_training)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
