"""Post-training checks for selected model and HGB comparator artifacts."""
from pathlib import Path
import sys
import numpy as np
from joblib import load
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.inference import predict_model_bundle


def test_hgb_comparator_artifact_predicts():
    models = load(ROOT / "models" / "weights" / "nirman_histgb.joblib")
    z = np.load(ROOT / "data" / "generated" / "test_id.npz")
    pred = np.maximum.accumulate(np.column_stack([m.predict(z["summary"][:5]) for m in models]), axis=1)
    assert len(models) == 9 and pred.shape == (5, 9) and np.isfinite(pred).all()
    assert np.all(pred[:, 1:] >= pred[:, :-1])


def test_baseline_artifact_predicts():
    baselines = load(ROOT / "models" / "weights" / "nirman_baselines.joblib")
    z = np.load(ROOT / "data" / "generated" / "test_id.npz")
    assert {"ridge", "knn1", "knn", "calibrated_log_quantiles"}.issubset(baselines)
    for name in ("ridge", "knn1", "knn"):
        pred = np.maximum.accumulate(baselines[name].predict(z["summary"][:5]), axis=1)
        assert pred.shape == (5, 9) and np.isfinite(pred).all()


def test_validation_selected_model_bundle_predicts():
    bundle = load(ROOT / "models" / "weights" / "nirman_selected.joblib")
    z = np.load(ROOT / "data" / "generated" / "test_id.npz")
    pred = np.vstack([predict_model_bundle(bundle, row) for row in z["summary"][:5]])
    assert pred.shape == (5, 9) and np.isfinite(pred).all()
    assert np.all(pred[:, 1:] >= pred[:, :-1])


if __name__ == "__main__":
    test_hgb_comparator_artifact_predicts()
    test_baseline_artifact_predicts()
    test_validation_selected_model_bundle_predicts()
    print("ok model artefact tests")
