"""Streamlit interface for the public synthetic NirmanNet demo."""
from pathlib import Path
import sys, json
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from joblib import load
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.generator import build_project
from data.build_dataset import graph_features
from sim.monte_carlo import TAUS
from models.inference import validate_project_domain, predict_model_bundle, rounded_deadline_probability

st.set_page_config(page_title="NirmanNet | Schedule Risk", page_icon="🏗️", layout="wide")
st.title("NirmanNet — Construction Schedule Risk Prototype")
st.caption("Public synthetic demo · Simulator-surrogate prototype · Not a project forecast")

@st.cache_resource
def get_artifacts():
    model_dir = ROOT / "models" / "weights"
    models = load(model_dir / "nirman_selected.joblib")
    config = json.loads((model_dir / "histgb_config.json").read_text())
    return models, config

with st.sidebar:
    st.header("Scenario configuration")
    towers = st.slider("Number of towers", 2, 4, 2)
    floors = st.slider("Floors per tower", 3, 10, 3)
    deadline = st.number_input("Deadline from modelled network start (days)", min_value=1.0, value=90.0, step=10.0)
    run = st.button("Assess core network", type="primary", use_container_width=True)

st.warning(
    "Scope: an illustrative core activity network only. Procurement, approvals, "
    "weather events, rework, commissioning, possession and dynamic resource "
    "constraints are not modelled. Durations are synthetic demo assumptions."
)
st.info(
    "All scenarios and fitted weights in this public demo are generated from "
    "the generic synthetic assumptions documented in the repository. Uniform "
    "independent activity durations are a simplifying modelling assumption."
)

if run:
    project = build_project(towers, floors, {}, np.random.default_rng(17))
    _, _, _, summary, cpm = graph_features(project)
    try:
        models, config = get_artifacts()
        validate_project_domain(project, summary, config)
        yq = predict_model_bundle(models, summary)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.stop()
    qdays = cpm * np.exp(yq)
    c1, c2, c3 = st.columns(3)
    c1.metric("Core-network CPM", f"{cpm:.1f} days")
    c2.metric("Predicted P50", f"{qdays[4]:.1f} days")
    c3.metric("Predicted P90", f"{qdays[8]:.1f} days")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=TAUS*100, y=qdays, mode="lines+markers", name="Predicted quantiles"))
    fig.add_hline(y=cpm, line_dash="dash", annotation_text="Deterministic CPM")
    fig.add_hline(y=deadline, line_dash="dot", annotation_text="Deadline")
    fig.update_layout(xaxis_title="Completion quantile (%)", yaxis_title="Core-network duration (days)", height=430)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe({"Quantile": [f"P{int(t*100)}" for t in TAUS], "Days": np.round(qdays, 1)}, hide_index=True, use_container_width=True)
    prob = rounded_deadline_probability(qdays, TAUS, deadline)
    if prob is None:
        st.warning("Probability not estimated: deadline outside predicted P10-P90 or quantile curve is degenerate.")
    else:
        st.metric("Approximate probability by deadline", f"{100*prob:.0f}%")
        st.caption("Inverse interpolation; rounded to nearest five percentage points. Approximate and simulator-based.")
    st.caption(f"Selected model: {config['selected_model_method']} · {towers} towers · {floors} floors/tower · {project.n} graph nodes")
else:
    st.write("Configure the scenario and select **Assess core network**.")
