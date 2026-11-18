"""Baselines to compare the SigWGAN generator against."""

from .ar1 import AR1Baseline, AR1Fit, fit_ar1

__all__ = ["AR1Baseline", "AR1Fit", "fit_ar1"]
