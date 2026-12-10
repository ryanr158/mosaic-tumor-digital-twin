from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from .tumor import Tumor, followup_tumor

@dataclass
class Adaptation:
    observed: Tumor
    dice: float
    volume_change_pct: float
    perfusion_mae: float
    perfusion_scale: float
    permeability_scale: float
    cost: float


def compare_masks(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    intersection = np.logical_and(a, b).sum()
    dice = 2 * intersection / (a.sum() + b.sum() + 1e-9)
    volume_change = 100 * (b.sum() - a.sum()) / (a.sum() + 1e-9)
    return float(dice), float(volume_change)


def recalibrate(baseline: Tumor, observed: Tumor) -> Adaptation:
    valid = observed.mask & baseline.mask
    difference = observed.perfusion - baseline.perfusion
    mae = float(np.mean(np.abs(difference[valid]))) if valid.any() else 0.0
    observed_mean = float(observed.perfusion[valid].mean()) if valid.any() else .4
    baseline_mean = float(baseline.perfusion[valid].mean()) if valid.any() else .4
    # Fit only perfusion and an exchange proxy to perfusion imaging, with bounded regularization.
    # Geometry updates come directly from the segmented synthetic follow-up mask.
    target_ratio = observed_mean / max(baseline_mean, 1e-6)
    fit = least_squares(lambda z: np.array([z[0] - target_ratio, .25 * (z[1] - target_ratio), .18 * (z[0] - 1), .18 * (z[1] - 1)]), x0=[1, 1], bounds=([.55, .55], [1.45, 1.45]))
    dice, volume_change = compare_masks(baseline.mask, observed.mask)
    return Adaptation(observed, dice, volume_change, mae, float(fit.x[0]), float(fit.x[1]), float(fit.cost))
