"""Reading and writing the OU datasets.

On-disk layout (created by ``python -m scripts.generate_ou_data``)::

    data/ou/<config>/train.pt   # float32 tensor, shape (10000, 51, 1)
    data/ou/<config>/val.pt     # float32 tensor, shape (2000, 51, 1)
    data/ou/<config>/test.pt    # float32 tensor, shape (2000, 51, 1)
    data/ou/<config>/meta.json  # parameters, grid, seeds, shapes, checksums

``<config>`` is a key of ``OU_CONFIGS`` (``main`` or ``slow``). Each ``.pt``
file holds a bare tensor (values only, no time column), so
``torch.load(path, weights_only=True)`` returns it directly.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

DEFAULT_ROOT = Path("data") / "ou"
SPLITS = ("train", "val", "test")


def tensor_sha256(x: torch.Tensor) -> str:
    """SHA-256 of a tensor's raw bytes (CPU, contiguous). Used to check reproducibility."""
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def dataset_dir(config: str, root: str | Path = DEFAULT_ROOT) -> Path:
    return Path(root) / config


def save_split(x: torch.Tensor, config: str, split: str, root: str | Path = DEFAULT_ROOT) -> Path:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    path = dataset_dir(config, root) / f"{split}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(x.detach().cpu().contiguous(), path)
    return path


def save_meta(meta: dict, config: str, root: str | Path = DEFAULT_ROOT) -> Path:
    path = dataset_dir(config, root) / "meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_meta(config: str, root: str | Path = DEFAULT_ROOT) -> dict:
    return json.loads((dataset_dir(config, root) / "meta.json").read_text(encoding="utf-8"))


def load_split(
    config: str,
    split: str,
    root: str | Path = DEFAULT_ROOT,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Load one split as a tensor of shape (N, L, 1), optionally moved to ``device``."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    path = dataset_dir(config, root) / f"{split}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Generate it with: python -m scripts.generate_ou_data --root {root}"
        )
    x = torch.load(path, map_location="cpu", weights_only=True)
    return x.to(device) if device is not None else x


def load_all(
    config: str,
    root: str | Path = DEFAULT_ROOT,
    *,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Load train/val/test as a dict."""
    return {s: load_split(config, s, root, device=device) for s in SPLITS}
