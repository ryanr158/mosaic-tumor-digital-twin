# MOSAIC — Adaptive Tumor Digital Twin

A local Streamlit research prototype for exploring heterogeneous synthetic PDAC tissue and illustrative combination-agent transport. All geometry, patient identifiers, physical values, imaging observations, and outputs are synthetic. This is not clinically validated and must not guide treatment.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens with a deterministic preconfigured case. Change the spatial field multipliers, hydraulic conductivity, pressure, and drug diffusivity/uptake/degradation controls in the sidebar, inspect the tumor overlays, then view independent drug fields at 0, 2, 6, 12, 24, or 48 simulated hours. In **Adaptive feedback**, select **Incorporate Follow-up Imaging** to generate a synthetic follow-up boundary and perfusion field, inspect discrepancy metrics, and compare static with recalibrated drug predictions. Reset returns to a baseline synthetic case. Scenario presets include baseline, increased stromal resistance, and adaptive recalibration.

## Architecture

- `app.py` — Streamlit dashboard, controls, Plotly visualizations, stateful adaptive workflow.
- `src/tumor.py` — reproducible lobulated mask, synthetic branching vessel network, correlated tissue fields, follow-up observation.
- `src/transport.py` — drug properties, effective diffusivity, Darcy-style velocity, plasma profiles, explicit advection-diffusion-exchange-removal solver.
- `src/adaptation.py` — mask comparison and bounded, regularized least-squares parameter fit.
- `tests/` — focused model, stability, and adaptation tests.

## Mathematical assumptions

Effective diffusivity is $$D_{eff}=D_0\phi^{1.7}\exp(-2.1S)$$, with local porosity $$\phi$$ and stromal density $$S$$. The synthetic interstitial pressure gradient drives Darcy-style flow $$v=-K\nabla P$$. Drug transport is approximated by $$\partial_t C=\nabla\cdot(D\nabla C)-\nabla\cdot(vC)+PS(C_p-C)-kC$$. The solver uses face fluxes for heterogeneous diffusion, first-order upwind advection, perfusion × permeability exchange, a saturating-rise/exponential-decay plasma profile, zero-flux edge approximation, nonnegative clipping, and a fixed 0.12-hour step on an 80×80 grid. Parameters are illustrative relative units, not fitted biological constants.

Combined exposure is a weighted sum of each drug's spatially normalized concentration map. Coverage is the proportion of tumor cells above an explicitly illustrative concentration cutoff; it is not a clinical endpoint.

## Adaptation and limitations

The follow-up observation changes a localized tumor boundary and regional perfusion. Dice, area change, and mean absolute perfusion error compare the observation against baseline. A regularized bounded least-squares routine estimates two global scales from perfusion fields only (perfusion and an exchange proxy); observed geometry/perfusion are then passed through the transport solver again. Imaging is not treated as a drug concentration measurement. No molecular, pathology, real patient, external API, or clinical dataset is loaded. This prototype omits full pharmacokinetics, binding, metabolism, cellular uptake, and clinical validation.

## Tests

Run `pytest -q`. Tests cover expected diffusivity response to stromal density and porosity, perfusion-related exchange and delivery, distinct agent predictions, nonnegative finite fields over the full 48-hour timeline, synthetic follow-up changes, bounded calibration, and recomputation of adaptive predictions.
