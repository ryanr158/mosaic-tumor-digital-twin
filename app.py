from dataclasses import replace
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from src.adaptation import recalibrate, compare_masks
from src.tumor import generate_tumor, followup_tumor
from src.transport import DRUGS, simulate_drug, coverage

st.set_page_config(page_title="MOSAIC | Tumor Digital Twin", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&display=swap');
:root{--ink:#e8eef6;--muted:#91a0b5;--panel:#111c2a;--line:#243449;--teal:#61d5c2;--blue:#66b8ff;--green:#70d6a5;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif} .stApp{background:#0a121e;color:var(--ink)}
.stAppHeader{background:#0a121e}.stToolbar{background:transparent}
.stApp, .stApp p, .stApp label, .stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stWidgetLabel"]{color:#d4deea!important}
[data-testid="stSidebar"]{background:#0e1926;border-right:1px solid #243449}
.block-container{padding-top:1.35rem;max-width:1500px}
.eyebrow{font-family:'DM Mono',monospace;color:#61d5c2;text-transform:uppercase;letter-spacing:.16em;font-size:.68rem}
.hero{display:flex;align-items:flex-start;justify-content:space-between;gap:1rem;border-bottom:1px solid #26374a;padding:0 0 1rem;margin-bottom:1.15rem}
.hero h1{font-size:2rem;letter-spacing:-.045em;margin:.2rem 0;color:#edf4fb}.sub{color:#9aa9bd;font-size:.94rem}
.badge{border:1px solid #286d69;background:#102b31;color:#8de1d2;padding:.43rem .68rem;border-radius:999px;font:500 .68rem 'DM Mono',monospace;white-space:nowrap}
.notice{border:1px solid #32435a;background:#111c2a;border-radius:8px;padding:.72rem .9rem;color:#bac7d6;font-size:.78rem;margin:.8rem 0 1rem}
.section-label{font:500 .68rem 'DM Mono',monospace;letter-spacing:.13em;text-transform:uppercase;color:#7f91a8;margin:.25rem 0 .65rem}
.metric-box{background:#111c2a;border:1px solid #243449;border-radius:8px;padding:.75rem .85rem;min-height:76px}
.metric-label{font: .65rem 'DM Mono',monospace;color:#91a0b5;text-transform:uppercase;letter-spacing:.08em}.metric-value{font-size:1.08rem;font-weight:600;color:#edf4fb;margin-top:.32rem;overflow-wrap:anywhere}
.stTabs [data-baseweb="tab-list"]{gap:1.2rem;border-bottom:1px solid #26374a}.stTabs [data-baseweb="tab"]{color:#a9b6c7;padding:0 0 .72rem}.stTabs [aria-selected="true"]{color:#61d5c2}
[data-testid="stPlotlyChart"]{border:1px solid #243449;border-radius:8px;overflow:hidden}
.stButton>button{border-radius:6px;border:1px solid #397d79;background:#123039;color:#b3eee2;font-weight:600}
.stButton>button:hover{border-color:#61d5c2;color:white}.stSlider [data-baseweb="slider"] div{background-color:#61d5c2}
hr{border-color:#26374a}.small-note{font-size:.76rem;color:#91a0b5;line-height:1.55}
[data-testid="stMetric"]{background:#111c2a;padding:.72rem .8rem;border:1px solid #243449;border-radius:8px}
</style>
""", unsafe_allow_html=True)

TIMES = (0, 2, 6, 12, 24, 48)
if "adaptation" not in st.session_state:
    st.session_state.adaptation = None
if "case_seed" not in st.session_state:
    st.session_state.case_seed = 23


def heatmap(field, mask, title, colorscale="Viridis", vessels=None, observed_mask=None, colorbar_title="relative"):
    arr = np.where(mask, field, np.nan)
    fig = go.Figure(go.Heatmap(z=arr, colorscale=colorscale, colorbar=dict(title=colorbar_title, thickness=12), hovertemplate="x %{x}<br>y %{y}<br>value %{z:.3f}<extra></extra>"))
    if observed_mask is not None:
        fig.add_trace(go.Contour(z=observed_mask.astype(float), contours=dict(start=.5, end=.5, size=1, coloring="none"), line=dict(color="#f4c95d", width=2), showscale=False, hoverinfo="skip", name="Observed boundary"))
    if vessels is not None:
        yy, xx = np.where(vessels)
        fig.add_trace(go.Scatter(x=xx, y=yy, mode="markers", marker=dict(color="#fb6b67", size=2.8, opacity=.9), name="Synthetic vessels", hovertemplate="Synthetic vessel<extra></extra>"))
    fig.update_layout(title=dict(text=title, font=dict(size=14)), height=410, margin=dict(l=8,r=12,t=45,b=8), paper_bgcolor="#111c2a", plot_bgcolor="#111c2a", font=dict(color="#cfdae7", family="DM Sans"), legend=dict(orientation="h", y=1.02, x=0), xaxis=dict(title="Grid x", showgrid=False, zeroline=False, scaleanchor="y"), yaxis=dict(title="Grid y", autorange="reversed", showgrid=False, zeroline=False), coloraxis_showscale=False)
    return fig


def exposure_and_series(result, mask):
    ts = result["times"]
    means = np.array([result["snapshots"][float(t)][mask].mean() if mask.any() else 0 for t in ts])
    return ts, means


with st.sidebar:
    st.markdown('<div class="eyebrow">MOSAIC / control room</div>', unsafe_allow_html=True)
    st.markdown("### Case configuration")
    scenario = st.selectbox("Demonstration scenario", ["Baseline tumor", "Increased stromal resistance", "Adaptive recalibration"], help="Each scenario uses a fixed synthetic seed for reproducibility.")
    if st.button("Reset synthetic case", use_container_width=True):
        st.session_state.case_seed = 23
        st.session_state.adaptation = None
        st.rerun()
    st.markdown("<div class='section-label'>Physical field multipliers</div>", unsafe_allow_html=True)
    stroma_mult = st.slider("Stromal density", .65, 1.65, 1.0 if scenario != "Increased stromal resistance" else 1.42, .01, help="Scales the spatial collagen field; higher values increase diffusive resistance.")
    porosity_mult = st.slider("Tissue porosity", .65, 1.35, .92 if scenario == "Increased stromal resistance" else 1.0, .01)
    perfusion_mult = st.slider("Regional perfusion", .55, 1.45, 1.0, .01)
    permeability_mult = st.slider("Vascular permeability", .5, 1.5, 1.0, .01)
    conductivity_mult = st.slider("Hydraulic conductivity", .55, 1.6, 1.0, .01)
    if st.button("Restore baseline parameters", use_container_width=True):
        st.session_state.adaptation = None
        st.session_state.case_seed += 1
        st.rerun()
    st.markdown("<div class='section-label'>Pressure & drug transport</div>", unsafe_allow_html=True)
    ifp = st.slider("Interstitial pressure (mmHg)", 5, 35, 18)
    vp = st.slider("Vascular pressure (mmHg)", 20, 55, 32)
    diffusivity_scale = st.slider("Drug diffusivity multiplier", .45, 1.65, 1.0, .01)
    uptake_scale = st.slider("Drug uptake multiplier", .5, 1.6, 1.0, .01)
    degradation_scale = st.slider("Drug degradation multiplier", .5, 1.6, 1.0, .01)
    drug_name = st.selectbox("Drug view", ["Gemcitabine", "Nab-paclitaxel", "Combined exposure", "Poor delivery regions"])
    sim_hour = st.select_slider("Simulation time (h)", options=list(TIMES), value=12)
    weight_a = st.slider("Combination weight · gemcitabine", 0.0, 1.0, .5, .05)

case = generate_tumor(seed=st.session_state.case_seed, stromal_multiplier=stroma_mult, porosity_multiplier=porosity_mult, perfusion_multiplier=perfusion_mult, permeability_multiplier=permeability_mult, conductivity_multiplier=conductivity_mult, pressure_mmHg=float(ifp))
active_drugs = {name: replace(drug, diffusivity=drug.diffusivity * diffusivity_scale, uptake=drug.uptake * uptake_scale, degradation=drug.degradation * degradation_scale) for name, drug in DRUGS.items()}
if scenario == "Adaptive recalibration" and st.session_state.adaptation is None:
    st.session_state.adaptation = recalibrate(case, followup_tumor(case))
# Each slider-driven rerun recomputes both drug fields through the same transport solver.
results = {name: simulate_drug(case, drug, times=TIMES, stromal_resistance=2.1, perfusion_scale=1.0, permeability_scale=1.0, pressure_mmHg=float(ifp), vascular_pressure=float(vp)) for name, drug in active_drugs.items()}

st.markdown('<div class="hero"><div><div class="eyebrow">Physics-informed research prototype · PDAC</div><h1>MOSAIC <span style="color:#61d5c2">/</span> Adaptive Tumor Digital Twin</h1><div class="sub">Spatially resolved, synthetic tumor delivery modeling</div></div><div class="badge">● SYNTHETIC CASE · ACTIVE</div></div>', unsafe_allow_html=True)
st.markdown('<div class="notice"><strong>Research prototype.</strong> Synthetic data and illustrative mathematical simulations. Not validated for clinical use and not a treatment recommendation.</div>', unsafe_allow_html=True)

status = "ADAPTIVE" if st.session_state.adaptation else ("STROMAL" if scenario == "Increased stromal resistance" else "READY")
volume = int(case.mask.sum())
cols = st.columns(5)
for col, label, value in zip(cols, ["CASE ID", "TUMOR TYPE", "MODEL GRID / AREA", "SIMULATION TIME", "MODEL STATUS"], ["SYN-PDAC-042", "PDAC · synthetic", f"{case.mask.shape[0]}² · {volume:,} cells", f"{sim_hour} h · cycle 1", status]):
    col.markdown(f'<div class="metric-box"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

st.markdown("<div class='section-label' style='margin-top:1.05rem'>Treatment timeline</div>", unsafe_allow_html=True)
stages = ["Baseline imaging", "Tumor reconstruction", "Delivery prediction", "Initial treatment", "Follow-up imaging", "Recalibration", "Updated prediction"]
active_count = len(stages) if st.session_state.adaptation else 3
stage_cols = st.columns(len(stages), gap="small")
for i, (col, title) in enumerate(zip(stage_cols, stages)):
    state = "COMPLETE" if i < active_count else "PENDING"
    border = "#397d79" if i < active_count else "#243449"
    tone = "#8de1d2" if i < active_count else "#91a0b5"
    col.markdown(f'<div style="min-height:54px;padding:.55rem .6rem;border:1px solid {border};border-radius:6px;background:#111c2a"><div style="font:500 .58rem \'DM Mono\',monospace;color:{tone}">{state}</div><div style="font-size:.72rem;color:#dce5ef;margin-top:.25rem">{title}</div></div>', unsafe_allow_html=True)

main_tab, delivery_tab, adaptive_tab, methods_tab = st.tabs(["Tumor digital twin", "Drug delivery", "Adaptive feedback", "Model & assumptions"])
with main_tab:
    left, right = st.columns([1.7, .75], gap="large")
    with left:
        overlay = st.selectbox("Spatial overlay", ["Stromal density", "Tissue porosity", "Regional perfusion", "Vascular permeability", "Interstitial pressure", "Hydraulic conductivity", "Vessel distance"])
        prop_map = {"Stromal density":(case.stroma,"Cividis"),"Tissue porosity":(case.porosity,"Viridis"),"Regional perfusion":(case.perfusion,"Turbo"),"Vascular permeability":(case.permeability,"Plasma"),"Interstitial pressure":(case.pressure,"Inferno"),"Hydraulic conductivity":(case.conductivity,"Viridis"),"Vessel distance":(case.vessel_distance,"Magma")}
        vals, colors = prop_map[overlay]
        fig = heatmap(vals, case.mask, f"Synthetic tumor · {overlay}", colors, case.vessels)
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo":False})
        st.markdown("<div class='small-note'>Tumor boundary and branching vessels are synthetic; heatmap encodes a spatially correlated field. Red points mark modeled vessel centerlines. Hover for cell-level values.</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section-label">Case parameters</div>', unsafe_allow_html=True)
        for name, value, unit in [("Stromal density", case.stroma[case.mask].mean(), "fraction"),("Porosity", case.porosity[case.mask].mean(), "fraction"),("Perfusion", case.perfusion[case.mask].mean(), "relative"),("Vascular exchange", case.permeability[case.mask].mean(), "relative"),("Interstitial pressure", case.pressure[case.mask].mean(), "mmHg")]:
            st.markdown(f'<div class="metric-box" style="margin-bottom:.5rem"><div class="metric-label">MEAN {name.upper()}</div><div class="metric-value">{value:.2f} <span style="font-size:.72rem;color:#91a0b5">{unit}</span></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-label" style="margin-top:1rem">Transport assumptions</div><p class="small-note">Grid-based tissue, no-flux tumor edge, synthetic vascular sources, and illustrative per-grid-hour coefficients. Spatial variation is retained when global controls change.</p>', unsafe_allow_html=True)

with delivery_tab:
    st.markdown('<div class="section-label">Independent agent distributions · synthetic concentration units</div>', unsafe_allow_html=True)
    c_a, c_b = st.columns(2, gap="large")
    snap_a = results["Gemcitabine"]["snapshots"][float(sim_hour)]
    snap_b = results["Nab-paclitaxel"]["snapshots"][float(sim_hour)]
    c_a.plotly_chart(heatmap(snap_a, case.mask, f"Gemcitabine · {sim_hour} h", "Blues", case.vessels, colorbar_title="a.u."), use_container_width=True, config={"displaylogo":False})
    c_b.plotly_chart(heatmap(snap_b, case.mask, f"Nab-paclitaxel · {sim_hour} h", "Greens", case.vessels, colorbar_title="a.u."), use_container_width=True, config={"displaylogo":False})
    exp_a = np.trapezoid([results["Gemcitabine"]["snapshots"][float(t)][case.mask].mean() for t in TIMES], TIMES)
    exp_b = np.trapezoid([results["Nab-paclitaxel"]["snapshots"][float(t)][case.mask].mean() for t in TIMES], TIMES)
    norm_a = snap_a / max(float(snap_a[case.mask].max()), 1e-9); norm_b = snap_b / max(float(snap_b[case.mask].max()), 1e-9)
    combo = weight_a * norm_a + (1-weight_a) * norm_b
    poor_a = (norm_a < .22) & case.mask; poor_b = (norm_b < .22) & case.mask
    map_options = {"Gemcitabine":(snap_a,"Blues"),"Nab-paclitaxel":(snap_b,"Greens"),"Combined exposure":(combo,"Viridis"),"Poor delivery regions":((poor_a.astype(float)+poor_b.astype(float)*2),"RdYlBu_r")}
    view_field, view_scale = map_options[drug_name]
    st.plotly_chart(heatmap(view_field, case.mask, f"Selected view · {drug_name} · {sim_hour} h", view_scale, case.vessels, colorbar_title="normalized" if drug_name in ("Combined exposure", "Poor delivery regions") else "a.u."), use_container_width=True, config={"displaylogo":False})
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Gemcitabine coverage", f"{coverage(snap_a, case.mask):.0%}", "illustrative threshold")
    m2.metric("Nab-paclitaxel coverage", f"{coverage(snap_b, case.mask):.0%}", "illustrative threshold")
    m3.metric("Relative exposure · GEM", f"{exp_a:.2f} a.u.·h")
    m4.metric("Relative exposure · NAB", f"{exp_b:.2f} a.u.·h")
    series = go.Figure()
    for n, color in [("Gemcitabine", "#66b8ff"), ("Nab-paclitaxel", "#70d6a5")]:
        ts, mean = exposure_and_series(results[n], case.mask)
        series.add_trace(go.Scatter(x=ts,y=mean,mode="lines+markers",name=n,line=dict(color=color,width=3)))
    series.update_layout(title="Mean intratumoral concentration over simulated time",xaxis_title="Time (h)",yaxis_title="Mean concentration (a.u.)",height=310,margin=dict(l=10,r=10,t=48,b=10),paper_bgcolor="#111c2a",plot_bgcolor="#111c2a",font=dict(color="#cfdae7"),legend=dict(orientation="h",y=1.12),xaxis=dict(gridcolor="#243449"),yaxis=dict(gridcolor="#243449"))
    st.plotly_chart(series,use_container_width=True,config={"displaylogo":False})

    st.markdown("<div class='section-label' style='margin-top:1rem'>Scenario comparison · synthetic presets</div>", unsafe_allow_html=True)
    compare_drug = st.selectbox("Agent for scenario comparison", list(active_drugs.keys()), key="scenario_compare_drug")
    preset_models = [
        ("Baseline", generate_tumor(seed=st.session_state.case_seed)),
        ("Stromal resistance", generate_tumor(seed=st.session_state.case_seed, stromal_multiplier=1.42, porosity_multiplier=.92)),
    ]
    adaptive_base = generate_tumor(seed=st.session_state.case_seed)
    adaptive_observation = followup_tumor(adaptive_base)
    adaptive_fit = recalibrate(adaptive_base, adaptive_observation)
    preset_models.append(("Adaptive recalibration", adaptive_observation))

    scenario_rows = []
    scenario_snapshots = {}
    for scenario_label, model_case in preset_models:
        perf_scale = adaptive_fit.perfusion_scale if scenario_label == "Adaptive recalibration" else 1.0
        perm_scale = adaptive_fit.permeability_scale if scenario_label == "Adaptive recalibration" else 1.0
        scenario_result = simulate_drug(
            model_case,
            active_drugs[compare_drug],
            times=TIMES,
            stromal_resistance=2.1,
            perfusion_scale=perf_scale,
            permeability_scale=perm_scale,
            pressure_mmHg=float(ifp),
            vascular_pressure=float(vp),
        )
        scenario_snapshots[scenario_label] = scenario_result["snapshots"][float(sim_hour)]
        for time in TIMES:
            concentration = scenario_result["snapshots"][float(time)]
            scenario_rows.append({
                "Scenario": scenario_label,
                "Time (h)": time,
                "Mean concentration (a.u.)": float(concentration[model_case.mask].mean()),
                "Coverage": coverage(concentration, model_case.mask),
            })

    scenario_df = pd.DataFrame(scenario_rows)
    scenario_colors = {"Baseline": "#66b8ff", "Stromal resistance": "#f4c95d", "Adaptive recalibration": "#61d5c2"}
    comparison_fig = make_subplots(specs=[[{"secondary_y": True}]])
    for scenario_label, group in scenario_df.groupby("Scenario", sort=False):
        comparison_fig.add_trace(go.Scatter(
            x=group["Time (h)"], y=group["Mean concentration (a.u.)"],
            mode="lines+markers", name=f"{scenario_label} · mean concentration",
            line=dict(color=scenario_colors[scenario_label], width=2.5),
        ), secondary_y=False)
        comparison_fig.add_trace(go.Scatter(
            x=group["Time (h)"], y=group["Coverage"],
            mode="lines", name=f"{scenario_label} · coverage",
            line=dict(color=scenario_colors[scenario_label], dash="dot", width=1.7),
            visible="legendonly",
        ), secondary_y=True)
    comparison_fig.update_layout(
        title=f"{compare_drug} · scenario concentration and coverage trajectories",
        height=390, margin=dict(l=8,r=8,t=50,b=8), paper_bgcolor="#111c2a",
        plot_bgcolor="#111c2a", font=dict(color="#cfdae7"),
        legend=dict(orientation="h", y=-.28), xaxis=dict(title="Time (h)", gridcolor="#243449"),
    )
    comparison_fig.update_yaxes(title_text="Mean concentration (a.u.)", gridcolor="#243449", secondary_y=False)
    comparison_fig.update_yaxes(title_text="Tumor coverage", tickformat=".0%", range=[0, 1], secondary_y=True)
    st.plotly_chart(comparison_fig, use_container_width=True, config={"displaylogo":False})

    coverage_fig = go.Figure(go.Bar(
        x=list(scenario_colors),
        y=[coverage(scenario_snapshots[label], model.mask) for label, model in preset_models],
        marker_color=[scenario_colors[label] for label in scenario_colors],
        text=[f"{coverage(scenario_snapshots[label], model.mask):.0%}" for label, model in preset_models],
        textposition="outside", hovertemplate="%{x}<br>Coverage %{y:.1%}<extra></extra>",
    ))
    coverage_fig.update_layout(
        title=f"{compare_drug} · tumor coverage at {sim_hour} h",
        yaxis=dict(title="Coverage", tickformat=".0%", range=[0, 1], gridcolor="#243449"),
        height=300, margin=dict(l=8,r=8,t=48,b=8), paper_bgcolor="#111c2a",
        plot_bgcolor="#111c2a", font=dict(color="#cfdae7"), showlegend=False,
    )
    st.plotly_chart(coverage_fig, use_container_width=True, config={"displaylogo":False})
    st.caption("Scenario presets hold other transport controls constant. Adaptive recalibration uses a synthetic follow-up observation and fitted global scaling; all values are illustrative, not clinical thresholds.")
    st.caption("Combination map is a weighted sum of individually normalized concentrations; exposure is time-integrated mean concentration. These quantities are not interchangeable or clinical thresholds.")

with adaptive_tab:
    st.markdown("### Update the virtual representation")
    st.markdown("Generate a new synthetic segmentation and perfusion observation, then fit bounded perfusion and exchange scaling. Imaging does **not** measure chemotherapy concentration.")
    if scenario == "Adaptive recalibration" and st.session_state.adaptation is None:
        st.info("Adaptive scenario selected. Incorporate follow-up imaging to run the calibration workflow.")
    if st.button("Incorporate Follow-up Imaging", type="primary"):
        observed = followup_tumor(case)
        st.session_state.adaptation = recalibrate(case, observed)
        st.rerun()
    adaptation = st.session_state.adaptation
    if adaptation is None:
        st.markdown("<div class='notice'>Workflow: baseline reconstruction → initial prediction → simulated follow-up imaging → bounded recalibration → updated prediction.</div>", unsafe_allow_html=True)
        st.markdown("**Baseline observation:** current tumor segmentation and perfusion fields are synthetic. Use the control above to create the follow-up measurement.")
    else:
        obs = adaptation.observed
        d1,d2,d3,d4 = st.columns(4)
        d1.metric("Boundary Dice", f"{adaptation.dice:.3f}")
        d2.metric("Synthetic area change", f"{adaptation.volume_change_pct:+.1f}%")
        d3.metric("Perfusion MAE", f"{adaptation.perfusion_mae:.3f}", "relative units")
        d4.metric("Inferred perfusion scale", f"{adaptation.perfusion_scale:.2f}×")
        st.markdown("<div class='small-note'>Observed: follow-up geometry and perfusion. Inferred: bounded global perfusion / exchange multipliers. Predicted: drug concentration fields recomputed from the adapted representation.</div>", unsafe_allow_html=True)
        q1,q2 = st.columns(2,gap="large")
        q1.plotly_chart(heatmap(case.perfusion,case.mask,"Baseline perfusion · predicted", "Turbo",case.vessels,observed_mask=obs.mask,colorbar_title="relative"),use_container_width=True,config={"displaylogo":False})
        q2.plotly_chart(heatmap(obs.perfusion,obs.mask,"Follow-up imaging · observed perfusion", "Turbo",obs.vessels,observed_mask=obs.mask,colorbar_title="relative"),use_container_width=True,config={"displaylogo":False})
        adapted_results = {name: simulate_drug(obs, drug, times=TIMES, stromal_resistance=2.1, perfusion_scale=adaptation.perfusion_scale, permeability_scale=adaptation.permeability_scale, pressure_mmHg=float(ifp), vascular_pressure=float(vp)) for name,drug in active_drugs.items()}
        selected_drug = st.selectbox("Compare drug prediction", list(DRUGS.keys()), key="adaptive_drug")
        static_c = results[selected_drug]["snapshots"][float(sim_hour)]
        adaptive_c = adapted_results[selected_drug]["snapshots"][float(sim_hour)]
        base_col, adapt_col = st.columns(2,gap="large")
        base_col.plotly_chart(heatmap(static_c,case.mask,f"Static baseline · {selected_drug} · {sim_hour}h","Viridis",case.vessels,colorbar_title="a.u."),use_container_width=True,config={"displaylogo":False})
        adapt_col.plotly_chart(heatmap(adaptive_c,obs.mask,f"Adaptive recalculation · {selected_drug} · {sim_hour}h","Viridis",obs.vessels,colorbar_title="a.u."),use_container_width=True,config={"displaylogo":False})
        difference = adaptive_c - static_c
        delta_fig = heatmap(difference,case.mask,"Adaptive − static concentration difference","RdBu",colorbar_title="a.u.")
        st.plotly_chart(delta_fig,use_container_width=True,config={"displaylogo":False})
        old_cov = coverage(static_c,case.mask); new_cov = coverage(adaptive_c,obs.mask)
        st.metric("Prediction change · mean absolute difference",f"{np.abs(difference[case.mask]).mean():.4f} a.u.",f"Coverage {old_cov:.0%} → {new_cov:.0%}")
        comp_rows=[]
        for name in active_drugs:
            for label, result, model in [("Static",results[name],case),("Adaptive",adapted_results[name],obs)]:
                vals=[result["snapshots"][float(t)][model.mask].mean() for t in TIMES]
                comp_rows.extend([{"Model":label,"Drug":name,"Time (h)":t,"Mean concentration":v,"Coverage":coverage(result["snapshots"][float(t)],model.mask)} for t,v in zip(TIMES,vals)])
        df=pd.DataFrame(comp_rows)
        fig=go.Figure()
        colors={"Static":"#8291a5","Adaptive":"#61d5c2"}
        for (model,name), group in df.groupby(["Model","Drug"]):
            fig.add_trace(go.Scatter(x=group["Time (h)"],y=group["Mean concentration"],mode="lines+markers",name=f"{model} · {name}",line=dict(color=colors[model],dash="solid" if name=="Gemcitabine" else "dash",width=2.5)))
        fig.update_layout(title="Static versus adaptive concentration trajectories",xaxis_title="Time (h)",yaxis_title="Mean concentration (a.u.)",height=350,margin=dict(l=8,r=8,t=48,b=8),paper_bgcolor="#111c2a",plot_bgcolor="#111c2a",font=dict(color="#cfdae7"),legend=dict(orientation="h",y=1.14),xaxis=dict(gridcolor="#243449"),yaxis=dict(gridcolor="#243449"))
        st.plotly_chart(fig,use_container_width=True,config={"displaylogo":False})

with methods_tab:
    st.markdown("### Transparent, illustrative model")
    st.markdown(r"""The prototype evolves two independent concentration fields on a 2D grid. Effective diffusivity is spatially heterogeneous:

$$D_{eff}(x)=D_0\,\phi(x)^{1.7}\exp[-2.1S(x)]$$

A Darcy-style velocity is derived from a synthetic pressure gradient, $$v=-K\nabla P$$. Each agent follows a conservative-grid explicit update for diffusion, upwind advection, vascular exchange, and first-order removal:

$$\frac{\partial C_i}{\partial t}=\nabla\cdot(D_i\nabla C_i)-\nabla\cdot(vC_i)+PS_i(C_{p,i}(t)-C_i)-k_iC_i$$

The source is perfusion × permeability × plasma availability. A saturating rise followed by exponential plasma decline is used as an illustrative profile. Computation uses a fixed synthetic 80×80 grid, fixed seeds, nonnegative clipping, and zero-flux approximations at the tumor edge.""")
    st.markdown("#### Calibration and scope")
    st.markdown("Follow-up imaging synthetically changes a localized tumor boundary and regional perfusion. Dice, area change, and perfusion MAE describe the observation mismatch. Bounded least-squares fits only two global scales (perfusion and vascular exchange proxy) with regularization; those parameters and the observed mask/perfusion are then used to recompute both drug fields. Imaging never supplies a drug concentration measurement.")
    st.warning("All patient identifiers, tissue geometry, physical values, drug transport coefficients, plasma profiles, and measurements are synthetic. This early-stage numerical illustration is not clinically calibrated, does not represent complete pharmacokinetics or efficacy, and must not be used for treatment decisions.")
    st.markdown("**Data provenance:** synthetic assumptions and model-generated outputs only. No external datasets, real patient data, APIs, or clinical recommendations are included.")

st.markdown("---")
st.markdown("<div class='small-note'>MOSAIC · Illustrative research prototype · Synthetic data only · Model-generated predictions are not validated for clinical use.</div>",unsafe_allow_html=True)
