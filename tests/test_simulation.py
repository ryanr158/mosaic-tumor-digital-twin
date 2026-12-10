import numpy as np
from src.tumor import generate_tumor
from src.transport import DRUGS, effective_diffusivity, simulate_drug


def test_stroma_reduces_effective_diffusivity():
    low = generate_tumor(stromal_multiplier=.7)
    high = generate_tumor(stromal_multiplier=1.35)
    d_low = effective_diffusivity(low, DRUGS["Gemcitabine"])
    d_high = effective_diffusivity(high, DRUGS["Gemcitabine"])
    assert d_high[high.mask].mean() < d_low[low.mask].mean()


def test_porosity_increases_effective_diffusivity():
    low = generate_tumor(porosity_multiplier=.75)
    high = generate_tumor(porosity_multiplier=1.2)
    drug = DRUGS["Gemcitabine"]
    assert effective_diffusivity(high, drug)[high.mask].mean() > effective_diffusivity(low, drug)[low.mask].mean()


def test_increased_perfusion_increases_exchange_and_delivery():
    low = generate_tumor(perfusion_multiplier=.65)
    high = generate_tumor(perfusion_multiplier=1.4)
    drug = DRUGS["Gemcitabine"]
    low_result = simulate_drug(low, drug, times=(6,), dt=.2)
    high_result = simulate_drug(high, drug, times=(6,), dt=.2)
    assert high_result["exchange"][high.mask].mean() > low_result["exchange"][low.mask].mean()
    assert high_result["snapshots"][6.0][high.mask].mean() > low_result["snapshots"][6.0][low.mask].mean()


def test_two_drugs_have_distinct_spatial_predictions():
    tumor = generate_tumor(size=56)
    gem = simulate_drug(tumor, DRUGS["Gemcitabine"], times=(12,), dt=.16)["snapshots"][12.0]
    nab = simulate_drug(tumor, DRUGS["Nab-paclitaxel"], times=(12,), dt=.16)["snapshots"][12.0]
    assert not np.allclose(gem[tumor.mask], nab[tumor.mask])
    assert np.std(gem[tumor.mask] - nab[tumor.mask]) > 1e-4


def test_output_dimensions_and_nonnegative_values():
    tumor = generate_tumor(size=48)
    result = simulate_drug(tumor, DRUGS["Nab-paclitaxel"], times=(0, 2, 6), dt=.18)
    assert set(result["snapshots"]) == {0.0, 2.0, 6.0}
    assert all(field.shape == tumor.mask.shape for field in result["snapshots"].values())
    assert min(field.min() for field in result["snapshots"].values()) >= 0


def test_transport_is_stable_through_48_hour_timeline():
    tumor = generate_tumor(size=52)
    for drug in DRUGS.values():
        result = simulate_drug(tumor, drug, times=(0, 2, 6, 12, 24, 48))
        for field in result["snapshots"].values():
            assert np.isfinite(field).all()
            assert field.min() >= 0
            assert field.max() < 2.0
