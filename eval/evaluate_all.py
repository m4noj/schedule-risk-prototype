"""Evaluate v3.2 surrogates, baselines, calibration, and MC reference noise."""
from __future__ import annotations
from pathlib import Path
import sys, json, csv
import numpy as np
from joblib import load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.monte_carlo import TAUS
from models.inference import predict_model_bundle

DATA = ROOT / "data" / "generated"
WEIGHTS = ROOT / "models" / "weights"
RES = ROOT / "results"
SPLITS = ["test_id", "test_high_size", "test_ood_range", "test_combined"]


def predict_hgb(models, X):
    raw = np.column_stack([m.predict(X) for m in models])
    return np.maximum.accumulate(raw, axis=1)


def bootstrap_mean_ci(values, seed=2026, n_boot=1000):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def deadline_probability_metrics(qdays, reference_q, reference_cdf, seed=2026):
    # Use independent high-simulation reference quantiles P20/P40/P60/P80 as
    # deadlines; do not derive deadlines from the model's own prediction knots.
    indices = [1, 3, 5, 7]
    project_abs_errors, project_signed_errors = [], []
    points = 0
    for i in range(len(qdays)):
        q = qdays[i]
        keep = np.r_[True, np.diff(q) > 1e-10]
        q_unique, p_unique = q[keep], TAUS[keep]
        if len(q_unique) < 2:
            continue
        local_abs, local_signed = [], []
        for j in indices:
            deadline = float(reference_q[i, j])
            p_ref = float(reference_cdf[i, j])
            if not np.isfinite(deadline) or not np.isfinite(p_ref):
                continue
            if q_unique[0] <= deadline <= q_unique[-1]:
                p_hat = float(np.interp(deadline, q_unique, p_unique))
                local_signed.append(p_hat - p_ref)
                local_abs.append(abs(p_hat - p_ref))
                points += 1
        if local_abs:
            project_abs_errors.append(float(np.mean(local_abs)))
            project_signed_errors.append(float(np.mean(local_signed)))
    candidate_points = len(qdays) * len(indices)
    if not project_abs_errors:
        return {"mae": None, "bias": None, "points": 0, "candidate_points": candidate_points,
                "unsupported_points": candidate_points, "supported_deadline_fraction": 0.0,
                "projects": 0,
                "mean_absolute_error_95pct_project_bootstrap_ci": [None, None],
                "mean_bias_95pct_project_bootstrap_ci": [None, None]}
    return {
        "mae": float(np.mean(project_abs_errors)),
        "bias": float(np.mean(project_signed_errors)),
        "points": points,
        "candidate_points": candidate_points,
        "unsupported_points": candidate_points - points,
        "supported_deadline_fraction": float(points / candidate_points) if candidate_points else 0.0,
        "projects": len(project_abs_errors),
        "mean_absolute_error_95pct_project_bootstrap_ci": bootstrap_mean_ci(project_abs_errors, seed),
        "mean_bias_95pct_project_bootstrap_ci": bootstrap_mean_ci(project_signed_errors, seed + 1),
        "deadline_reference": "independent high-simulation Monte Carlo P20/P40/P60/P80 knots",
    }


def evaluate_prediction(pred_y, z, seed):
    cpm = z["cpm"].astype(float)
    T = z["T"].astype(float)
    qdays = cpm[:, None] * np.exp(pred_y)
    has_reference = np.isfinite(z["reference_q_days"]).all()
    trueq = (z["reference_q_days"].astype(float) if has_reference
             else np.quantile(T, TAUS, axis=1).T)
    abs_err = np.abs(qdays - trueq)
    mae_by = abs_err.mean(axis=0)
    project_mae = abs_err.mean(axis=1)
    project_coverage = np.mean(T[:, :, None] <= qdays[:, None, :], axis=1)
    pooled_coverage = np.mean(T[:, :, None] <= qdays[:, None, :], axis=(0, 1))
    project_cov_error = np.abs(project_coverage - TAUS[None, :]).mean(axis=1)
    result = {
        "quantile_mae_days_by_level": mae_by.tolist(),
        "mean_quantile_mae_days": float(mae_by.mean()),
        "mean_quantile_mae_95pct_project_bootstrap_ci": bootstrap_mean_ci(project_mae, seed),
        "mean_signed_quantile_error_days": float((qdays - trueq).mean()),
        "pooled_coverage_by_level": pooled_coverage.tolist(),
        "pooled_mean_absolute_coverage_error": float(np.abs(pooled_coverage - TAUS).mean()),
        "mean_per_project_coverage_error_95pct_project_bootstrap_ci": bootstrap_mean_ci(project_cov_error, seed + 1000),
        "per_project_mean_absolute_coverage_error_mean": float(project_cov_error.mean()),
        "per_project_mean_absolute_coverage_error_median": float(np.median(project_cov_error)),
        "per_project_mean_absolute_coverage_error_p90": float(np.quantile(project_cov_error, 0.9)),
        "per_project_mean_absolute_coverage_error_max": float(project_cov_error.max()),
        "deadline_probability": deadline_probability_metrics(
            qdays, z["reference_q_days"], z["reference_cdf_at_knots"], seed + 2000
        ) if has_reference else {"mae": None, "bias": None, "points": 0},
        "reference": "independent high-simulation Monte Carlo quantiles" if has_reference else "test-sample empirical quantiles",
    }
    return result, qdays, trueq, project_coverage


def main():
    RES.mkdir(parents=True, exist_ok=True)
    model_path = WEIGHTS / "nirman_histgb.joblib"
    if not model_path.exists():
        raise SystemExit("Trained model missing. Run python train/train_histgb.py first.")
    config = json.loads((WEIGHTS / "histgb_config.json").read_text())
    best_hgb = load(model_path)
    selected_bundle = load(WEIGHTS / "nirman_selected.joblib")
    sample_models = load(WEIGHTS / "nirman_histgb_sample_quantile.joblib")
    squared_models = load(WEIGHTS / "nirman_histgb_label_squared.joblib")
    baseline = load(WEIGHTS / "nirman_baselines.joblib")
    baseline_q = np.asarray(baseline["calibrated_log_quantiles"], dtype=float)

    methods = {
        "Validation_selected_model": lambda X: np.vstack([predict_model_bundle(selected_bundle, row) for row in X]),
        "HGB_best_variant": lambda X: predict_hgb(best_hgb, X),
        "HGB_sample_level_quantile": lambda X: predict_hgb(sample_models, X),
        "HGB_squared_empirical_quantile": lambda X: predict_hgb(squared_models, X),
        "Ridge_empirical_quantile": lambda X: np.maximum.accumulate(baseline["ridge"].predict(X), axis=1),
        "KNN_1_neighbour_lookup": lambda X: np.maximum.accumulate(baseline["knn1"].predict(X), axis=1),
        "KNN_nearest_neighbour": lambda X: np.maximum.accumulate(baseline["knn"].predict(X), axis=1),
        "Calibrated_CPM": lambda X: np.tile(baseline_q, (len(X), 1)),
        "Deterministic_CPM": lambda X: np.zeros((len(X), len(TAUS)), dtype=float),
    }

    all_metrics = {
        "schema_version": "public-demo-1.0",
        "evaluation_target": "synthetic simulator outputs; not completed-project outcomes",
        "quantiles": TAUS.tolist(),
        "selected_model": config["selected_model_method"],
        "models": {"validation_selected": selected_bundle["method"]}, "splits": {},
    }
    rows = []
    plotdata = {}
    for split_idx, split in enumerate(SPLITS):
        with np.load(DATA / f"{split}.npz") as zz:
            z = {k: zz[k] for k in zz.files}
        X = z["summary"].astype(np.float32)
        if X.shape[1] != len(config["input_feature_names"]):
            raise ValueError(f"{split}: feature schema does not match model configuration")
        if not np.isfinite(z["reference_q_days"]).all():
            raise ValueError(f"{split}: high-simulation reference quantiles are missing")
        split_metrics = {}
        for method_idx, (method, predictor) in enumerate(methods.items()):
            pred_y = predictor(X)
            m, qdays, trueq, pcov = evaluate_prediction(pred_y, z, 2026 + split_idx*31 + method_idx)
            m["test_projects"] = int(len(X))
            m["unique_feature_vectors"] = int(np.unique(X, axis=0).shape[0])
            m["mc_test_simulations_per_project"] = int(z["T"].shape[1])
            m["reference_simulations_per_project"] = int(z["reference_sims"][0])
            m["observed_tower_range"] = [int(z["metadata"][:, 0].min()), int(z["metadata"][:, 0].max())]
            m["observed_floor_range"] = [int(z["metadata"][:, 1].min()), int(z["metadata"][:, 1].max())]
            split_metrics[method] = m
            rows.append({
                "split": split, "model": method,
                "mean_quantile_mae_days": m["mean_quantile_mae_days"],
                "quantile_mae_ci_low": m["mean_quantile_mae_95pct_project_bootstrap_ci"][0],
                "quantile_mae_ci_high": m["mean_quantile_mae_95pct_project_bootstrap_ci"][1],
                "pooled_coverage_error": m["pooled_mean_absolute_coverage_error"],
                "project_coverage_ci_low": m["mean_per_project_coverage_error_95pct_project_bootstrap_ci"][0],
                "project_coverage_ci_high": m["mean_per_project_coverage_error_95pct_project_bootstrap_ci"][1],
                "per_project_coverage_error_mean": m["per_project_mean_absolute_coverage_error_mean"],
                "deadline_probability_mae": m["deadline_probability"]["mae"],
                "deadline_supported_fraction": m["deadline_probability"]["supported_deadline_fraction"],
                "deadline_probability_ci_low": m["deadline_probability"]["mean_absolute_error_95pct_project_bootstrap_ci"][0],
                "deadline_probability_ci_high": m["deadline_probability"]["mean_absolute_error_95pct_project_bootstrap_ci"][1],
            })
            plotdata[f"{split}_{method}_qdays"] = qdays
            if method == "Validation_selected_model":
                plotdata[f"{split}_trueq"] = trueq
                plotdata[f"{split}_coverage"] = pcov
                plotdata[f"{split}_cpm"] = z["cpm"]
                plotdata[f"{split}_T"] = z["T"]
                test_emp_q = np.quantile(z["T"], TAUS, axis=1).T
                noise = np.abs(test_emp_q - trueq).mean(axis=1)
                all_metrics.setdefault("monte_carlo_reference_noise", {})[split] = {
                    "test_sample_quantile_vs_high_sim_reference_mae_days": float(noise.mean()),
                    "per_project_mae_95pct_bootstrap_ci": bootstrap_mean_ci(noise, 1000 + split_idx),
                    "test_simulations_per_project": int(z["T"].shape[1]),
                    "reference_simulations_per_project": int(z["reference_sims"][0]),
                }
            print(split, method, json.dumps({
                "mae_days": m["mean_quantile_mae_days"],
                "coverage_error": m["pooled_mean_absolute_coverage_error"],
                "deadline_mae": m["deadline_probability"]["mae"],
            }), flush=True)
        all_metrics["splits"][split] = split_metrics

    all_metrics["baseline_definitions"] = {
        "Deterministic_CPM": "All predicted quantiles equal deterministic CPM.",
        "Calibrated_CPM": "CPM multiplied by global training-sample quantiles of log(T/CPM).",
        "Ridge_empirical_quantile": "Standardised Ridge on per-project empirical quantile labels.",
        "KNN_1_neighbour_lookup": "One nearest training record in standardised 36D feature space; fitted to per-project empirical quantile labels.",
        "KNN_nearest_neighbour": "Five-neighbour distance-weighted regression on standardised 36D predictors and empirical quantile labels.",
        "high_sim_reference": "Independent high-simulation Monte Carlo estimates used as a non-deployable reference, not a predictive model.",
    }
    (RES / "metrics_all.json").write_text(json.dumps(all_metrics, indent=2))
    with (RES / "metrics_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(RES / "predictions_for_plots.npz", **plotdata)
    print("Saved public synthetic demo metrics and predictions to", RES)


if __name__ == "__main__":
    main()
