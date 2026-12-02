"""Training loop, configuration and checkpoints for the LSTM + Sig-W1 generator.

The procedure follows the authors' ``SigWGANTrainer``
(``lib/trainers/sig_wgan.py`` in https://github.com/SigCGANs/Sig-Wasserstein-GANs):
no discriminator; at every step a fresh batch of noise is pushed through the
generator, the Sig-W1 distance to the fixed expected signature of the training
set is computed in closed form (paper Eq. 7) and back-propagated; Adam with a
StepLR schedule (x0.95 every 128 steps). Differences, all deliberate:

* the target expected signature and the augmentation (time + zero basepoint)
  come from the Part 2 loss; the default objective settings are the ones
  selected by the Part 3 tuning (see ``TrainConfig``);
* the checkpoint kept as "best" is chosen on the **validation** split (the
  authors pick it on their test data), using the selection score of
  :class:`~sigwgan_ou.training.metrics.ValidationMonitor`;
* k!-normalisation, dyadic multi-scale windows and value scaling (options of the
  authors' code), an unbiased estimator and gradient clipping
  (see :mod:`sigwgan_ou.training.objective`).
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import torch

from ..data.io import DEFAULT_ROOT, load_meta, load_split, tensor_sha256
from ..models import GeneratorConfig, LSTMGenerator, count_parameters
from .metrics import ValidationMonitor
from .objective import ESTIMATORS, SigWObjective

CHECKPOINT_FORMAT = 1


@dataclass
class TrainConfig:
    # data
    data_config: str = "main"
    data_root: str = str(DEFAULT_ROOT)
    # objective (Part 2 loss + Part 3 options). Defaults = the configuration selected by the
    # Part 3 tuning (docs/part3_lstm_training.md, section 8); the Part 2 default loss is
    # depth=3, normalise=False, dyadic_levels=0.
    depth: int = 5
    normalise: bool = True
    estimator: str = "plugin"
    dyadic_levels: int = 3
    value_std: float | None = None  # if set: loss sees values scaled so that std(train) = value_std
    # generator
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    # optimisation (Adam + StepLR as in the authors' SigWGAN configs; batch from the tuning)
    batch_size: int = 8192
    n_steps: int = 3000
    lr: float = 1e-3
    lr_step: int = 128
    lr_gamma: float = 0.95
    grad_clip: float | None = None
    # validation / checkpoint selection
    eval_every: int = 100
    n_eval: int = 10_000
    # reproducibility / hardware
    seed: int = 0
    device: str = "auto"
    fast_signature: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.generator, dict):
            self.generator = GeneratorConfig(**self.generator)
        if self.estimator not in ESTIMATORS:
            raise ValueError(f"estimator must be one of {ESTIMATORS}")
        for name in ("depth", "batch_size", "n_steps", "lr_step", "eval_every", "n_eval"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.estimator == "unbiased" and self.batch_size < 2:
            raise ValueError("unbiased estimator needs batch_size >= 2")
        if self.value_std is not None and not self.value_std > 0:
            raise ValueError("value_std must be > 0 or None")
        if int(self.dyadic_levels) < 0:
            raise ValueError("dyadic_levels must be >= 0")
        if not self.lr > 0 or not 0 < self.lr_gamma <= 1:
            raise ValueError("need lr > 0 and 0 < lr_gamma <= 1")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["generator"] = self.generator.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown TrainConfig keys: {sorted(unknown)}")
        return cls(**d)

    def resolved_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def value_scale_for(cfg: TrainConfig, train: torch.Tensor) -> float:
    """Factor applied to path values inside the loss: value_std / std(train), or 1."""
    if cfg.value_std is None:
        return 1.0
    return float(cfg.value_std / train.double().std().item())


def build_objective(cfg: TrainConfig, train: torch.Tensor, device: torch.device) -> SigWObjective:
    """Part 2 loss(es) fitted on the training split (time + basepoint augmentation)."""
    return SigWObjective.from_paths(
        train, cfg.depth, dyadic_levels=cfg.dyadic_levels, normalise=cfg.normalise,
        estimator=cfg.estimator, fast=cfg.fast_signature, value_scale=value_scale_for(cfg, train),
    ).to(device)


def train(cfg: TrainConfig, out_dir: str | Path | None = None, *, verbose: bool = True) -> dict:
    """Train one generator. Returns a result dict; writes checkpoints if ``out_dir`` is given.

    Files written to ``out_dir``: ``best.pt`` (best validation score),
    ``final.pt`` (last step), ``history.json`` (per-evaluation log and summary).
    """
    device = cfg.resolved_device()
    meta = load_meta(cfg.data_config, cfg.data_root)
    dt = float(meta["grid"]["dt"])
    train_paths = load_split(cfg.data_config, "train", cfg.data_root)
    val_paths = load_split(cfg.data_config, "val", cfg.data_root)
    if train_paths.shape[1] != cfg.generator.seq_len:
        raise ValueError(f"generator seq_len {cfg.generator.seq_len} != data length {train_paths.shape[1]}")

    torch.manual_seed(cfg.seed)
    model = LSTMGenerator(cfg.generator).to(device)
    objective = build_objective(cfg, train_paths.to(device), device)
    monitor = ValidationMonitor(train_paths, val_paths, dt=dt).to(device)
    noise_gen = torch.Generator(device=device)
    noise_gen.manual_seed(cfg.seed + 1_000_003)
    eval_seed = 7_919 + cfg.seed  # fixed noise for every evaluation of this run

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.lr_step, gamma=cfg.lr_gamma)

    history: list[dict] = []
    best = {"score": math.inf, "step": None, "state": None, "metrics": None}
    window: list[float] = []
    window_sig: list[float] = []

    def evaluate(step: int) -> dict:
        fake = model.sample(cfg.n_eval, seed=eval_seed, device=device)
        rec = {"step": step, "lr": optimizer.param_groups[0]["lr"]}
        if window:
            rec["train_objective"] = sum(window) / len(window)
            rec["train_sigw1_plugin"] = sum(window_sig) / len(window_sig)
        rec.update(monitor(fake))
        return rec

    _sync(device)
    t0 = time.perf_counter()
    rec = evaluate(0)
    history.append(rec)
    eval_time = 0.0
    for step in range(1, cfg.n_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        fake = model(model.sample_noise(cfg.batch_size, generator=noise_gen, device=device))
        loss = objective(fake)
        loss.backward()
        if cfg.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()
        window.append(loss.detach())
        if cfg.estimator == "plugin" and not cfg.normalise and cfg.dyadic_levels == 0 and cfg.value_std is None:
            window_sig.append(loss.detach())
        else:
            with torch.no_grad():
                window_sig.append(objective.plugin_value(fake.detach()))

        if step % cfg.eval_every == 0 or step == cfg.n_steps:
            window = [float(v) for v in window]
            window_sig = [float(v) for v in window_sig]
            if not all(math.isfinite(v) for v in window):
                raise FloatingPointError(f"non-finite training objective before step {step}")
            te = time.perf_counter()
            rec = evaluate(step)
            _sync(device)
            eval_time += time.perf_counter() - te
            window, window_sig = [], []
            history.append(rec)
            if rec["score"] < best["score"]:
                best = {"score": rec["score"], "step": step, "metrics": rec,
                        "state": copy.deepcopy(model.state_dict())}
            if verbose:
                print(
                    f"[{cfg.data_config} seed={cfg.seed}] step {step:5d}  obj={rec['train_objective']:.3e}"
                    f"  sigw1(batch)={rec['train_sigw1_plugin']:.4f}  W1/floor={rec['marginal_w1_ratio']:.2f}"
                    f"  corr/floor={rec['corr_mae_ratio']:.2f}  score={rec['score']:.2f}"
                    f"  theta_ar1={rec['ar1_theta']:.3f}",
                    flush=True,
                )
    _sync(device)
    wall = time.perf_counter() - t0
    if best["state"] is None:  # every score was NaN: keep the last state, flag it
        best = {"score": math.nan, "step": cfg.n_steps, "metrics": history[-1],
                "state": copy.deepcopy(model.state_dict())}

    # Sampling time for a test-sized batch (2000 paths), measured after a warm-up call.
    model.sample(16, seed=0, device=device)
    _sync(device)
    ts = time.perf_counter()
    model.sample(2000, seed=1, device=device)
    _sync(device)
    sample_time = time.perf_counter() - ts

    summary = {
        "config": cfg.to_dict(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "n_parameters": count_parameters(model),
        "loss_value_scale": objective.value_scale,
        "data_sha256": {s: meta["splits"][s]["sha256"] for s in ("train", "val")},
        "train_target_check": tensor_sha256(train_paths) == meta["splits"]["train"]["sha256"],
        "floors": monitor.floors,
        "val_summary": monitor.val_summary,
        "wall_time_s": wall,
        "train_time_s": wall - eval_time,  # excludes validation evaluations
        "sample_time_2000_s": sample_time,
        "best_step": best["step"],
        "best": best["metrics"],
        "final": history[-1],
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_checkpoint(out / "best.pt", best["state"], cfg, step=best["step"], metrics=best["metrics"])
        save_checkpoint(out / "final.pt", model.state_dict(), cfg, step=cfg.n_steps, metrics=history[-1])
        (out / "history.json").write_text(
            json.dumps({"summary": summary, "history": history}, indent=1) + "\n", encoding="utf-8"
        )
    return {"summary": summary, "history": history, "model": model, "best_state": best["state"]}


def save_checkpoint(path, state_dict, cfg: TrainConfig, *, step: int, metrics: dict | None) -> None:
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "generator_config": cfg.generator.to_dict(),
            "train_config": cfg.to_dict(),
            "step": step,
            "val_metrics": metrics,
            "state_dict": {k: v.detach().cpu() for k, v in state_dict.items()},
        },
        path,
    )


def load_generator(path, device: str | torch.device = "cpu") -> tuple[LSTMGenerator, dict]:
    """Rebuild a generator from a checkpoint. Returns ``(model, checkpoint_dict)``."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format {ckpt.get('format')!r}")
    model = LSTMGenerator(GeneratorConfig(**ckpt["generator_config"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
