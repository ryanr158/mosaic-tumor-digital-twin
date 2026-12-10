from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt

@dataclass
class Tumor:
    mask: np.ndarray
    vessels: np.ndarray
    stroma: np.ndarray
    porosity: np.ndarray
    perfusion: np.ndarray
    permeability: np.ndarray
    pressure: np.ndarray
    conductivity: np.ndarray
    vessel_distance: np.ndarray
    seed: int = 23


def generate_tumor(size: int = 80, seed: int = 23, stromal_multiplier: float = 1.0, porosity_multiplier: float = 1.0, perfusion_multiplier: float = 1.0, permeability_multiplier: float = 1.0, conductivity_multiplier: float = 1.0, pressure_mmHg: float = 18.0) -> Tumor:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    theta = np.arctan2(y, x)
    radius = np.sqrt((x / 0.83) ** 2 + (y / 0.69) ** 2)
    boundary = 1 + 0.055 * np.sin(4 * theta + 0.4) + 0.035 * np.cos(7 * theta - 0.8) + 0.018 * np.sin(11 * theta)
    mask = radius < boundary
    noise = gaussian_filter(rng.normal(size=(size, size)), sigma=size / 14)
    noise = (noise - noise[mask].mean()) / (noise[mask].std() + 1e-6)
    # Vessel centerlines are deterministic synthetic branching polylines with a mild spatial bias.
    vessels = np.zeros((size, size), dtype=bool)
    cy, cx = int(size * .50), int(size * .49)
    paths = [
        [(cy, 3), (cy - 1, size // 3), (cy, cx), (cy - 2, size - 4)],
        [(cy, cx), (size // 3, size // 2), (size // 5, size * 2 // 3)],
        [(cy, cx), (size * 2 // 3, size // 2), (size * 4 // 5, size // 3)],
        [(cy, cx), (size // 3, size // 3), (size // 4, size // 4)],
        [(cy, cx), (size * 2 // 3, size * 2 // 3), (size * 3 // 4, size * 3 // 4)],
    ]
    for path in paths:
        for (y0, x0), (y1, x1) in zip(path[:-1], path[1:]):
            n = max(abs(y1-y0), abs(x1-x0)) + 1
            yy = np.linspace(y0, y1, n).astype(int).clip(0, size-1)
            xx = np.linspace(x0, x1, n).astype(int).clip(0, size-1)
            vessels[yy, xx] = True
    # Branching microvessels radiate from internal nodes; deterministic seed keeps a case repeatable.
    for _ in range(28):
        sy = int(rng.integers(size // 4, 3 * size // 4)); sx = int(rng.integers(size // 4, 3 * size // 4))
        if not mask[sy, sx]:
            continue
        angle = rng.uniform(0, 2 * np.pi); length = int(rng.integers(size // 14, size // 6))
        yy = (sy + np.linspace(0, length, length + 1) * np.sin(angle)).astype(int).clip(0, size - 1)
        xx = (sx + np.linspace(0, length, length + 1) * np.cos(angle)).astype(int).clip(0, size - 1)
        vessels[yy, xx] |= mask[yy, xx]
    vessels &= mask
    distance = distance_transform_edt(~vessels)
    vessel_field = np.exp(-distance / (size * .075))
    stroma_base = np.clip(.50 + .19 * noise + .22 * np.clip(radius, 0, 1) + .12 * np.exp(-((x + .3)**2 + (y-.16)**2)/.12), .12, .95)
    porosity_base = np.clip(.82 - .52 * stroma_base + .10 * noise, .12, .85)
    perf_base = np.clip(.18 + .62 * vessel_field + .16 * np.exp(-((x-.33)**2+(y+.22)**2)/.13) - .12 * np.clip(radius,0,1) + .07*noise, .04, 1.0)
    perm_base = np.clip(.15 + .70 * vessel_field + .10 * noise, .03, 1.0)
    stroma = np.clip(stroma_base * stromal_multiplier, .04, 1.0)
    porosity = np.clip(porosity_base * porosity_multiplier, .05, 1.0)
    perfusion = np.clip(perf_base * perfusion_multiplier, .01, 1.2)
    permeability = np.clip(perm_base * permeability_multiplier, .01, 1.5)
    pressure = pressure_mmHg * (.64 + .36 * np.exp(-distance / (size * .28))) * mask
    conductivity = np.clip(.9 * porosity**1.5 * (1-stroma)**1.2 * conductivity_multiplier, .015, 1.0) * mask
    return Tumor(mask, vessels, stroma*mask, porosity*mask, perfusion*mask, permeability*mask, pressure, conductivity, distance, seed)


def followup_tumor(tumor: Tumor, seed: int = 71) -> Tumor:
    size = tumor.mask.shape[0]
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    # Synthetic observation: focal inferior-margin shrinkage plus a smaller lateral perfusion shift.
    shrink = ((x + .02)**2 / .28**2 + (y - .47)**2 / .32**2) < 1
    updated_mask = tumor.mask & ~shrink
    perfusion = tumor.perfusion.copy()
    perfusion *= np.where((x > .22) & (y < .15), .62, 1.0)
    perfusion *= np.where((x < -.30) & (y > -.18), 1.24, 1.0)
    rng = np.random.default_rng(seed)
    noise = gaussian_filter(rng.normal(0, .015, (size, size)), 2)
    perfusion = np.clip(perfusion + noise * tumor.mask, 0, 1.2) * updated_mask
    fields = [tumor.stroma.copy(), tumor.porosity.copy(), perfusion, tumor.permeability.copy(), tumor.pressure.copy(), tumor.conductivity.copy()]
    for f in fields:
        f *= updated_mask
    vessels = tumor.vessels & updated_mask
    dist = distance_transform_edt(~vessels)
    return Tumor(updated_mask, vessels, *fields[:2], fields[2], fields[3], fields[4], fields[5], dist, tumor.seed)
