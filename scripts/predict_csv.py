"""Predict a CSV with the selected public demo model only when its DAG matches the supported template family."""
from pathlib import Path
import sys, argparse, json
import numpy as np
from joblib import load
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.load_project_csv import load_project_csv, validate_supported_generated_template
from data.build_dataset import graph_features
from sim.monte_carlo import TAUS
from models.inference import validate_project_domain, predict_model_bundle, rounded_deadline_probability

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("csv", help="CSV task network")
p.add_argument("--deadline", type=float, default=None)
a = p.parse_args()
project = load_project_csv(a.csv)
try:
    validate_supported_generated_template(project)
except ValueError as exc:
    raise SystemExit(f"CSV cannot be passed to the public demo surrogate: {exc}")
_, _, _, summary, cpm = graph_features(project)
model_dir = ROOT / "models" / "weights"
model_path = model_dir / "nirman_selected.joblib"
if not model_path.exists():
    raise SystemExit("Trained model missing. Run python train/train_histgb.py")
config = json.loads((model_dir / "histgb_config.json").read_text())
try:
    validate_project_domain(project, summary, config)
except ValueError as exc:
    raise SystemExit(str(exc))
models = load(model_path)
yq = predict_model_bundle(models, summary)
qdays = cpm * np.exp(yq)
prob = rounded_deadline_probability(qdays, TAUS, a.deadline) if a.deadline is not None else None
note = "Not requested." if a.deadline is None else (
    "Approximate inverse interpolation; rounded to nearest five percentage points."
    if prob is not None else "Not estimated: deadline outside P10-P90 or quantile curve is degenerate."
)
print(json.dumps({
    "schema_version": "public-demo-1.0", "activities": project.n - 1,
    "edges": len(project.edges), "cpm_core_network_days": round(cpm, 2),
    "quantiles_days": {f"P{int(t*100)}": round(float(q), 2) for t, q in zip(TAUS, qdays)},
    "deadline_days": a.deadline, "deadline_probability_estimate": prob,
    "deadline_probability_note": note,
    "warning": "CSV is accepted only for the exact supported generated DAG family. This remains synthetic simulator emulation, not real-project validation.",
}, indent=2))
