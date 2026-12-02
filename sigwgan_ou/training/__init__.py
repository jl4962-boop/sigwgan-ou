"""Part 3: Sig-W1 training of the LSTM generator."""

from .metrics import ValidationMonitor, correlation_mae, covariance_mae, marginal_w1, path_summary
from .objective import ESTIMATORS, SigWObjective, dyadic_windows, fast_signature, level_weights
from .trainer import TrainConfig, build_objective, load_generator, save_checkpoint, train

__all__ = [
    "ESTIMATORS", "SigWObjective", "TrainConfig", "ValidationMonitor", "build_objective",
    "correlation_mae", "covariance_mae", "dyadic_windows", "fast_signature", "level_weights", "load_generator",
    "marginal_w1", "path_summary", "save_checkpoint", "train",
]
