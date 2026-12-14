"""Generate v3.2 model-comparison and calibration figures."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "plots"
OUT.mkdir(parents=True, exist_ok=True)
metrics = json.loads((ROOT / "results" / "metrics_all.json").read_text())
p = np.load(ROOT / "results" / "predictions_for_plots.npz")
splits = ["test_id", "test_high_size", "test_ood_range", "test_combined"]
labels = ["In-domain", "High-size tail", "Range stress", "Combined stress"]
methods = ["Validation_selected_model", "HGB_best_variant", "HGB_sample_level_quantile", "HGB_squared_empirical_quantile",
           "Ridge_empirical_quantile", "KNN_1_neighbour_lookup", "KNN_nearest_neighbour", "Calibrated_CPM", "Deterministic_CPM"]
method_labels = ["Validation-selected", "Best HGB", "Sample-level HGB", "Squared-label HGB", "Ridge", "1-NN lookup", "5-NN", "Calibrated CPM", "CPM"]

# Monte Carlo completion distribution for one fixed, synthetic test scenario.
T = p["test_id_T"][0]
cpm = float(p["test_id_cpm"][0])
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(T, bins=50, density=True, alpha=0.75)
for q, style in [(0.5, "-"), (0.8, "--"), (0.9, ":")]:
    ax.axvline(np.quantile(T, q), linestyle=style, label=f"MC P{int(q*100)} = {np.quantile(T,q):.1f} d")
ax.axvline(cpm, color="black", linestyle="-.", label=f"CPM = {cpm:.1f} d")
ax.set(xlabel="Core-network duration (days)", ylabel="Density", title="Monte Carlo distribution — synthetic test scenario")
ax.legend(); fig.tight_layout(); fig.savefig(OUT/"completion_distribution.png", dpi=180); plt.close(fig)

# Compare models across each evaluation regime.
fig, ax = plt.subplots(figsize=(13, 6))
x = np.arange(len(splits)); width = 0.095
for i, (method, label) in enumerate(zip(methods, method_labels)):
    vals = [metrics["splits"][s][method]["mean_quantile_mae_days"] for s in splits]
    ax.bar(x + (i-(len(methods)-1)/2)*width, vals, width, label=label)
ax.set_xticks(x, labels, rotation=10); ax.set_ylabel("Mean P10–P90 quantile MAE (days)")
ax.set_title("Surrogate and baseline comparison against high-simulation references")
ax.legend(ncol=4); fig.tight_layout(); fig.savefig(OUT/"model_comparison_mae.png", dpi=180); plt.close(fig)

# Marginal quantile calibration for the selected model.
fig, ax = plt.subplots(figsize=(7, 6)); ax.plot([0,1],[0,1],"k--",label="Ideal")
for split, label in zip(splits, labels):
    ax.plot(np.asarray(metrics["quantiles"]),
            metrics["splits"][split]["Validation_selected_model"]["pooled_coverage_by_level"],
            marker="o", label=label)
ax.set(xlabel="Nominal quantile", ylabel="Empirical coverage", title="Pooled quantile calibration", xlim=(0,1), ylim=(0,1))
ax.legend(); fig.tight_layout(); fig.savefig(OUT/"quantile_calibration.png", dpi=180); plt.close(fig)

# Predicted vs independent high-simulation reference quantiles.
true = p["test_id_trueq"]; pred = p["test_id_Validation_selected_model_qdays"]
fig, ax = plt.subplots(figsize=(7, 6)); ax.scatter(true.ravel(), pred.ravel(), s=9, alpha=0.35)
lo = min(true.min(), pred.min()); hi = max(true.max(), pred.max()); ax.plot([lo,hi],[lo,hi],"k--")
ax.set(xlabel="High-simulation reference quantile (days)", ylabel="Predicted quantile (days)", title="Prediction vs independent MC reference — in-domain")
fig.tight_layout(); fig.savefig(OUT/"predicted_vs_reference.png", dpi=180); plt.close(fig)

# Error by quantile level.
fig, ax = plt.subplots(figsize=(9,5))
for split, label in zip(splits, labels):
    ax.plot(np.arange(10,100,10), metrics["splits"][split]["Validation_selected_model"]["quantile_mae_days_by_level"], marker="o", label=label)
ax.set(xlabel="Quantile (%)", ylabel="Absolute quantile error (days)", title="Validation-selected model quantile error by level")
ax.legend(); fig.tight_layout(); fig.savefig(OUT/"quantile_error_by_level.png", dpi=180); plt.close(fig)

# Deadline probability error across models and splits.
mat = np.asarray([[metrics["splits"][s][m]["deadline_probability"]["mae"] or np.nan for m in methods] for s in splits])
fig, ax = plt.subplots(figsize=(12,5)); im = ax.imshow(mat, aspect="auto")
ax.set_xticks(np.arange(len(method_labels)), method_labels, rotation=25, ha="right")
ax.set_yticks(np.arange(len(labels)), labels); ax.set_title("Deadline-probability MAE at independent reference deadlines")
fig.colorbar(im, ax=ax, label="Absolute probability error")
fig.tight_layout(); fig.savefig(OUT/"deadline_probability_error.png", dpi=180); plt.close(fig)

# Per-project calibration error distribution summary.
fig, ax = plt.subplots(figsize=(8,5))
vals = [metrics["splits"][s]["Validation_selected_model"]["per_project_mean_absolute_coverage_error_p90"] for s in splits]
ax.bar(np.arange(len(splits)), vals); ax.set_xticks(np.arange(len(splits)), labels, rotation=10)
ax.set_ylabel("90th percentile per-project coverage error")
ax.set_title("Project-level calibration error — validation-selected model")
fig.tight_layout(); fig.savefig(OUT/"per_project_calibration.png", dpi=180); plt.close(fig)

# Finite-simulation reference noise proxy.
noise = [metrics["monte_carlo_reference_noise"][s]["test_sample_quantile_vs_high_sim_reference_mae_days"] for s in splits]
model_mae = [metrics["splits"][s]["Validation_selected_model"]["mean_quantile_mae_days"] for s in splits]
fig, ax = plt.subplots(figsize=(9,5)); xx=np.arange(len(splits)); w=.36
ax.bar(xx-w/2, model_mae, w, label="Validation-selected model MAE")
ax.bar(xx+w/2, noise, w, label="3,000-sim sampling-noise proxy")
ax.set_xticks(xx, labels, rotation=10); ax.set_ylabel("Mean quantile error (days)")
ax.set_title("Model error versus finite-MC reference noise"); ax.legend()
fig.tight_layout(); fig.savefig(OUT/"simulation_noise_floor.png", dpi=180); plt.close(fig)

print(f"Generated 8 v3.2 plots in {OUT}")
