import numpy as np
from src.adaptation import compare_masks, recalibrate
from src.tumor import followup_tumor, generate_tumor
from src.transport import DRUGS, simulate_drug


def test_followup_changes_geometry_and_perfusion():
    baseline = generate_tumor()
    observed = followup_tumor(baseline)
    dice, volume = compare_masks(baseline.mask, observed.mask)
    assert dice < 1.0
    assert volume < 0
    assert np.mean(np.abs(observed.perfusion[observed.mask] - baseline.perfusion[observed.mask])) > 0


def test_calibration_changes_relevant_parameters_within_bounds():
    baseline = generate_tumor()
    observed = followup_tumor(baseline)
    fit = recalibrate(baseline, observed)
    assert .55 <= fit.perfusion_scale <= 1.45
    assert .55 <= fit.permeability_scale <= 1.45
    assert fit.perfusion_scale != 1.0


def test_adaptive_prediction_recomputed_from_observation_and_fit():
    baseline = generate_tumor(size=52)
    observed = followup_tumor(baseline)
    fit = recalibrate(baseline, observed)
    drug = DRUGS["Gemcitabine"]
    static = simulate_drug(baseline, drug, times=(12,))["snapshots"][12.0]
    adaptive = simulate_drug(observed, drug, times=(12,), perfusion_scale=fit.perfusion_scale, permeability_scale=fit.permeability_scale)["snapshots"][12.0]
    assert not np.allclose(static, adaptive)
    assert np.all(adaptive[~observed.mask] == 0)
