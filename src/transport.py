from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter
from .tumor import Tumor

@dataclass(frozen=True)
class Drug:
    name: str
    diffusivity: float
    exchange: float
    uptake: float
    degradation: float
    plasma_half_life: float
    color: str

DRUGS = {
    "Gemcitabine": Drug("Gemcitabine", .075, .13, .024, .012, 8.0, "#66b8ff"),
    "Nab-paclitaxel": Drug("Nab-paclitaxel", .029, .085, .018, .009, 12.0, "#70d6a5"),
}


def effective_diffusivity(tumor: Tumor, drug: Drug, stromal_resistance: float = 2.1) -> np.ndarray:
    return drug.diffusivity * tumor.porosity**1.7 * np.exp(-stromal_resistance * tumor.stroma) * tumor.mask


def velocity_field(tumor: Tumor, vascular_pressure: float = 32.0) -> tuple[np.ndarray, np.ndarray]:
    # Synthetic interstitial pressure is higher near vascular sources and approaches IFP elsewhere.
    pressure = tumor.pressure.copy()
    pressure[tumor.vessels] = vascular_pressure
    smooth_p = gaussian_filter(pressure, sigma=1.1)
    gy, gx = np.gradient(smooth_p)
    vx = -tumor.conductivity * gx
    vy = -tumor.conductivity * gy
    return vx * tumor.mask, vy * tumor.mask


def plasma_profile(time_h: float, half_life_h: float, peak_h: float = 1.0) -> float:
    if time_h <= 0:
        return 0.0
    return float((1 - np.exp(-time_h / peak_h)) * np.exp(-np.log(2) * time_h / half_life_h))


def simulate_drug(tumor: Tumor, drug: Drug, times=(0, 2, 6, 12, 24, 48), porosity_scale=1.0, stromal_resistance=2.1, perfusion_scale=1.0, permeability_scale=1.0, pressure_mmHg=18.0, vascular_pressure=32.0, dt=.12) -> dict:
    """Explicit conservative-grid approximation of advection-diffusion-exchange-decay.

    No-flux boundary is approximated by zeroing flux at the synthetic tumor edge. Coefficients
    are illustrative per-grid-hour quantities; dt is selected for a stable grid-scale diffusion.
    """
    max_time = float(max(times))
    size = tumor.mask.shape[0]
    D = effective_diffusivity(tumor, drug, stromal_resistance) * porosity_scale
    exchange = drug.exchange * tumor.perfusion * tumor.permeability * perfusion_scale * permeability_scale
    uptake = drug.uptake + drug.degradation
    vx, vy = velocity_field(tumor, vascular_pressure)
    # keep advection term modest and dimensional within the unit-grid discretization
    vx = vx * (pressure_mmHg / 18.0) * .025
    vy = vy * (pressure_mmHg / 18.0) * .025
    concentration = np.zeros((size, size), dtype=np.float64)
    snapshots = {0.0: concentration.copy()}
    targets = sorted(float(t) for t in times if t > 0)
    t = 0.0
    steps = int(np.ceil(max_time / dt)) if max_time else 0
    dt_actual = max_time / steps if steps else dt
    for _ in range(steps):
        t += dt_actual
        c = concentration
        # Face-centered arithmetic diffusivity and flux divergence preserve local mass absent sources/sinks.
        d_x = .5 * (D[:, 1:] + D[:, :-1])
        d_y = .5 * (D[1:, :] + D[:-1, :])
        flux_x = np.zeros_like(c); flux_y = np.zeros_like(c)
        flux_x[:, 1:-1] = d_x[:, 1:] * (c[:, 2:] - c[:, 1:-1]) - d_x[:, :-1] * (c[:, 1:-1] - c[:, :-2])
        flux_y[1:-1, :] = d_y[1:, :] * (c[2:, :] - c[1:-1, :]) - d_y[:-1, :] * (c[1:-1, :] - c[:-2, :])
        # First-order upwind advection in conservative flux form.
        adv_x = np.zeros_like(c); adv_y = np.zeros_like(c)
        u_face = .5 * (vx[:, 1:] + vx[:, :-1])
        c_up = np.where(u_face >= 0, c[:, :-1], c[:, 1:])
        ax = u_face * c_up
        adv_x[:, 1:-1] = ax[:, 1:] - ax[:, :-1]
        v_face = .5 * (vy[1:, :] + vy[:-1, :])
        c_up_y = np.where(v_face >= 0, c[:-1, :], c[1:, :])
        ay = v_face * c_up_y
        adv_y[1:-1, :] = ay[1:, :] - ay[:-1, :]
        plasma = plasma_profile(t, drug.plasma_half_life)
        source = exchange * (plasma - c)
        concentration = np.maximum(0.0, c + dt_actual * (flux_x + flux_y - adv_x - adv_y + source - uptake * c))
        concentration *= tumor.mask
        for target in targets:
            if target not in snapshots and t >= target:
                snapshots[target] = concentration.copy()
    for target in targets:
        if target not in snapshots:
            snapshots[target] = concentration.copy()
    return {"snapshots": snapshots, "diffusivity": D, "exchange": exchange, "times": np.array(sorted(snapshots))}


def exposure_curve(result: dict, tumor: Tumor) -> tuple[np.ndarray, np.ndarray]:
    times = result["times"]
    averages = np.array([result["snapshots"][float(t)][tumor.mask].mean() for t in times])
    exposure = np.trapezoid(averages, times) if len(times) > 1 else 0.0
    return times, averages


def coverage(concentration: np.ndarray, mask: np.ndarray, threshold: float = .06) -> float:
    values = concentration[mask]
    return float(np.mean(values >= threshold)) if values.size else 0.0
