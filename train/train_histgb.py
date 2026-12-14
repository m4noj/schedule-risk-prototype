"""Train v3.2 HGB models and simple baselines.

Primary quantile HGB is fitted to individual Monte Carlo outcomes with each
project's predictor vector repeated for its futures. A squared-error model on
empirical project quantiles is retained as a methodological comparator.
"""
from pathlib import Path
import sys, json, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from joblib import dump

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.build_dataset import SUMMARY_FEATURE_NAMES
from sim.monte_carlo import TAUS
from sim.generator import NOMINAL_SCALE_TRAIN, RANGE_SCALE_TRAIN

DATA = ROOT / "data" / "generated"
OUT = ROOT / "models" / "weights"
OUT.mkdir(parents=True, exist_ok=True)
FEATURE_COUNT = 36
SEED = 2026


def load_split(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def empirical_project_quantiles(y):
    return np.quantile(y, TAUS, axis=1).T.astype(np.float32)


def pinball_loss(y_samples, pred_quantiles):
    # y_samples: (projects, MC outcomes); pred_quantiles: (projects, 9)
    err = y_samples[:, :, None] - pred_quantiles[:, None, :]
    return float(np.maximum(TAUS[None, None, :] * err,
                             (TAUS[None, None, :] - 1.0) * err).mean())


def fit_hgb_sample_quantiles(X, y, seed):
    n_projects, n_sims = y.shape
    X_expanded = np.repeat(X, n_sims, axis=0)
    y_expanded = y.reshape(-1)
    models = []
    t0 = time.perf_counter()
    for tau in TAUS:
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=float(tau), learning_rate=0.07,
            max_iter=120, max_leaf_nodes=15, min_samples_leaf=30,
            l2_regularization=1.0, random_state=seed,
        )
        model.fit(X_expanded, y_expanded)
        models.append(model)
        print(f"trained sample-level HGB P{int(tau*100)}", flush=True)
    return models, time.perf_counter() - t0, X_expanded.shape[0]


def fit_hgb_squared_quantile_labels(X, y, seed):
    Yq = empirical_project_quantiles(y)
    models = []
    t0 = time.perf_counter()
    for j, tau in enumerate(TAUS):
        model = HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.07, max_iter=120,
            max_leaf_nodes=15, min_samples_leaf=15,
            l2_regularization=1.0, random_state=seed,
        )
        model.fit(X, Yq[:, j])
        models.append(model)
        print(f"trained empirical-label squared-error HGB P{int(tau*100)}", flush=True)
    return models, time.perf_counter() - t0


def predict_models(models, X):
    raw = np.column_stack([m.predict(X) for m in models])
    return np.maximum.accumulate(raw, axis=1)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="2026,2027",
                        help="comma-separated random seeds for sample-level HGB repeats")
    args = parser.parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if not seeds:
        parser.error("at least one seed is required")
    train = load_split(DATA / "train.npz")
    val = load_split(DATA / "validation.npz")
    X = train["summary"].astype(np.float32)
    y = train["y"].astype(np.float32)
    Xv = val["summary"].astype(np.float32)
    yv = val["y"].astype(np.float32)
    if X.ndim != 2 or X.shape[1] != FEATURE_COUNT:
        raise ValueError(f"Expected {FEATURE_COUNT} training features; got {X.shape}")
    if Xv.ndim != 2 or Xv.shape[1] != FEATURE_COUNT:
        raise ValueError(f"Expected {FEATURE_COUNT} validation features; got {Xv.shape}")
    if not all(np.isfinite(a).all() for a in (X, y, Xv, yv)):
        raise ValueError("Non-finite data encountered")

    sample_candidates = []
    sample_seed_scores = {}
    sample_seed_seconds = {}
    expanded_rows = len(X) * y.shape[1]
    t_sample_total = time.perf_counter()
    for seed in seeds:
        candidate, seconds, _ = fit_hgb_sample_quantiles(X, y, seed)
        score = pinball_loss(yv, predict_models(candidate, Xv))
        sample_candidates.append((score, seed, candidate))
        sample_seed_scores[str(seed)] = score
        sample_seed_seconds[str(seed)] = round(seconds, 3)
    sample_candidates.sort(key=lambda item: item[0])
    best_sample_score, best_sample_seed, sample_models = sample_candidates[0]
    sample_seconds = time.perf_counter() - t_sample_total

    squared_models, squared_seconds = fit_hgb_squared_quantile_labels(X, y, SEED)

    Yq = empirical_project_quantiles(y)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(X, Yq)
    knn1 = make_pipeline(StandardScaler(), KNeighborsRegressor(
        n_neighbors=1, weights="distance", p=2,
    ))
    knn1.fit(X, Yq)
    knn = make_pipeline(StandardScaler(), KNeighborsRegressor(
        n_neighbors=min(5, len(X)), weights="distance", p=2,
    ))
    knn.fit(X, Yq)

    # Calibrated CPM is a global empirical quantile of training log(T/CPM).
    calibrated_log_quantiles = np.quantile(y.reshape(-1), TAUS).astype(float)

    val_sample_pred = predict_models(sample_models, Xv)
    val_squared_pred = predict_models(squared_models, Xv)
    val_ridge_pred = np.maximum.accumulate(ridge.predict(Xv), axis=1)
    val_knn1_pred = np.maximum.accumulate(knn1.predict(Xv), axis=1)
    val_knn_pred = np.maximum.accumulate(knn.predict(Xv), axis=1)
    val_calibrated = np.tile(calibrated_log_quantiles, (len(Xv), 1))
    validation = {
        "HGB_sample_level_pinball": float(best_sample_score),
        "HGB_squared_empirical_quantile_pinball": pinball_loss(yv, val_squared_pred),
        "Ridge_empirical_quantile_pinball": pinball_loss(yv, val_ridge_pred),
        "KNN_1_neighbour_lookup_pinball": pinball_loss(yv, val_knn1_pred),
        "KNN_empirical_quantile_pinball": pinball_loss(yv, val_knn_pred),
        "Calibrated_CPM_pinball": pinball_loss(yv, val_calibrated),
    }
    candidate_scores = {
        "HGB_sample_level": validation["HGB_sample_level_pinball"],
        "HGB_squared_empirical_quantile": validation["HGB_squared_empirical_quantile_pinball"],
        "Ridge_empirical_quantile": validation["Ridge_empirical_quantile_pinball"],
        "KNN_1_neighbour_lookup": validation["KNN_1_neighbour_lookup_pinball"],
        "KNN_nearest_neighbour": validation["KNN_empirical_quantile_pinball"],
        "Calibrated_CPM": validation["Calibrated_CPM_pinball"],
    }
    best_hgb_name = min(
        ["HGB_sample_level", "HGB_squared_empirical_quantile"],
        key=lambda name: candidate_scores[name],
    )
    best_hgb_models = sample_models if best_hgb_name == "HGB_sample_level" else squared_models
    selected_name = min(candidate_scores, key=candidate_scores.get)
    if selected_name == "HGB_sample_level":
        selected_bundle = {"method": selected_name, "kind": "hgb", "models": sample_models}
    elif selected_name == "HGB_squared_empirical_quantile":
        selected_bundle = {"method": selected_name, "kind": "hgb", "models": squared_models}
    elif selected_name == "Ridge_empirical_quantile":
        selected_bundle = {"method": selected_name, "kind": "regressor", "model": ridge}
    elif selected_name == "KNN_1_neighbour_lookup":
        selected_bundle = {"method": selected_name, "kind": "regressor", "model": knn1}
    elif selected_name == "KNN_nearest_neighbour":
        selected_bundle = {"method": selected_name, "kind": "regressor", "model": knn}
    else:
        selected_bundle = {"method": selected_name, "kind": "constant", "log_quantiles": calibrated_log_quantiles}


    dump(sample_models, OUT / "nirman_histgb_sample_quantile.joblib", compress=3)
    dump(squared_models, OUT / "nirman_histgb_label_squared.joblib", compress=3)
    dump(best_hgb_models, OUT / "nirman_histgb.joblib", compress=3)
    dump(selected_bundle, OUT / "nirman_selected.joblib", compress=3)
    dump({"ridge": ridge, "knn1": knn1, "knn": knn,
          "calibrated_log_quantiles": calibrated_log_quantiles},
         OUT / "nirman_baselines.joblib", compress=3)

    meta = {
        "schema_version": "public-demo-1.0",
        "selected_model_method": selected_name,
        "selected_model_validation_pinball": candidate_scores[selected_name],
        "selected_hgb_comparator": best_hgb_name,
        "selection_rule": "lowest validation pinball loss across HGB sample-level, HGB squared-label, Ridge, 1-NN, 5-NN and calibrated-CPM candidates; validation configurations are disjoint from training configurations",
        "validation_candidate_pinball_loss_log_ratio": candidate_scores,
        "models": {
            "sample_level_quantile_hgb": "Each project summary vector repeated for each sampled log(T/CPM) outcome; separate pinball-loss HGB per tau.",
            "squared_empirical_quantile_hgb": "Squared-error HGB fitted to per-project empirical quantile labels; comparator for finite-sample label-noise correction.",
            "ridge": "Standardised Ridge regression fitted to per-project empirical quantile labels.",
            "knn1": "Standardised 1-nearest-training-record lookup fitted to per-project empirical quantile labels.",
            "knn": "Standardised 5-neighbour distance-weighted KNN fitted to per-project empirical quantile labels.",
            "calibrated_cpm": "Global training-sample quantiles of log(T/CPM), independent of project features.",
        },
        "input_features": FEATURE_COUNT,
        "input_feature_names": SUMMARY_FEATURE_NAMES,
        "input_definition": "32 activity-type summary features + tower count + floor count + log CPM + edge count",
        "quantiles": TAUS.tolist(),
        "train_projects": int(len(X)),
        "train_unique_feature_vectors": int(np.unique(X, axis=0).shape[0]),
        "train_mc_samples": int(y.size),
        "expanded_sample_level_training_rows": int(expanded_rows),
        "validation_projects": int(len(Xv)),
        "validation_mc_samples_per_project": int(yv.shape[1]),
        "validation_pinball_loss_log_ratio": validation,
        "train_seconds": {
            "sample_level_hgb_total": round(sample_seconds, 3),
            "squared_empirical_label_hgb": round(squared_seconds, 3),
        },
        "nominal_scale_training_range": list(NOMINAL_SCALE_TRAIN),
        "range_scale_training_range": list(RANGE_SCALE_TRAIN),
        "training_feature_min": X.min(axis=0).astype(float).tolist(),
        "training_feature_max": X.max(axis=0).astype(float).tolist(),
        "random_seed": SEED,
        "sample_level_hgb_seed_scores_validation_pinball": sample_seed_scores,
        "sample_level_hgb_seed_fit_seconds": sample_seed_seconds,
        "best_sample_level_seed": int(best_sample_seed),
        "number_of_sample_level_training_seeds": len(seeds),
    }
    (OUT / "histgb_config.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
