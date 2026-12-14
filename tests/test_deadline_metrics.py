"""Tests for deadline probability evaluation against independent MC knots."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.evaluate_all import deadline_probability_metrics
from sim.monte_carlo import TAUS


def test_deadline_probability_evaluation_runs_and_is_finite():
    rng = np.random.default_rng(7)
    T = rng.normal(100, 10, size=(4, 5000))
    reference_q = np.quantile(T, TAUS, axis=1).T
    reference_cdf = np.asarray([[(T[i] <= d).mean() for d in reference_q[i]] for i in range(len(T))])
    pred_q = reference_q.copy()
    result = deadline_probability_metrics(pred_q, reference_q, reference_cdf)
    assert result["points"] > 0
    assert 0 <= result["mae"] <= 1
    assert np.isfinite(result["bias"])
    assert result["projects"] == 4
    assert result["points"] == result["candidate_points"] == 16
    assert result["supported_deadline_fraction"] == 1.0
    assert len(result["mean_absolute_error_95pct_project_bootstrap_ci"]) == 2


if __name__ == "__main__":
    test_deadline_probability_evaluation_runs_and_is_finite()
    print("ok deadline probability evaluation")
