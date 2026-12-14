"""Inference helpers and explicit domain checks for the public synthetic demo."""
import numpy as np
from sim.generator import (
    N_REAL_TYPES, BASE_DAYS, REL_HALF_RANGE,
    NOMINAL_SCALE_TRAIN, RANGE_SCALE_TRAIN,
)


def validate_project_domain(project, summary, config, tolerance=1e-5):
    """Check explicit supported input bounds, not the random sample min/max.

    The finite training sample's observed extrema are not the model's intended
    domain. A valid point near a declared bound may fall outside those extrema.
    """
    towers = int(project.params.get("n_towers", 0))
    floors = int(project.params.get("n_floors", 0))
    if not 2 <= towers <= 4 or not 3 <= floors <= 10:
        raise ValueError("Supported synthetic demo domain is 2-4 towers and 3-10 floors per tower")

    if "nominal_scales" in project.params and "range_scales" in project.params:
        nominal = np.asarray(project.params["nominal_scales"], dtype=float)
        ranges = np.asarray(project.params["range_scales"], dtype=float)
    else:
        nominal, ranges = [], []
        for typ in range(N_REAL_TYPES):
            mask = project.type_id == typ
            if not mask.any():
                raise ValueError(f"CSV is missing activity type {typ}")
            n_values = np.asarray(project.base[mask], dtype=float) / float(BASE_DAYS[typ])
            r_values = np.asarray(project.sigma[mask], dtype=float) / float(REL_HALF_RANGE[typ])
            if np.ptp(n_values) > tolerance or np.ptp(r_values) > tolerance:
                raise ValueError(
                    "CSV activity durations/ranges vary within an activity type. "
                    "The trained surrogate only supports one activity-type-level "
                    "multiplier shared across that type's generated activities."
                )
            nominal.append(float(n_values.mean()))
            ranges.append(float(r_values.mean()))
        nominal = np.asarray(nominal)
        ranges = np.asarray(ranges)

    nlo, nhi = config.get("nominal_scale_training_range", NOMINAL_SCALE_TRAIN)
    rlo, rhi = config.get("range_scale_training_range", RANGE_SCALE_TRAIN)
    if nominal.shape != (N_REAL_TYPES,) or ranges.shape != (N_REAL_TYPES,):
        raise ValueError("Input duration multiplier schema does not match the trained model")
    if np.any(nominal < nlo-tolerance) or np.any(nominal > nhi+tolerance):
        raise ValueError(f"Nominal activity-type multipliers must lie in [{nlo}, {nhi}]")
    if np.any(ranges < rlo-tolerance) or np.any(ranges > rhi+tolerance):
        raise ValueError(f"Uncertainty multipliers must lie in [{rlo}, {rhi}]")
    summary = np.asarray(summary, dtype=float)
    expected_features = int(config.get("input_features", 36))
    if summary.shape != (expected_features,):
        raise ValueError(f"Expected {expected_features} summary features; received {summary.shape}")
    if not np.isfinite(summary).all():
        raise ValueError("Input summary contains non-finite feature values")
    return True


def predict_log_quantiles(models, summary):
    x = np.asarray(summary, dtype=np.float32).reshape(1, -1)
    raw = np.column_stack([model.predict(x) for model in models])[0]
    return np.maximum.accumulate(raw)


def rounded_deadline_probability(qdays, taus, deadline):
    q = np.asarray(qdays, dtype=float)
    keep = np.r_[True, np.diff(q) > 1e-10]
    q = q[keep]
    p = np.asarray(taus, dtype=float)[keep]
    if len(q) < 2 or deadline < q[0] or deadline > q[-1]:
        return None
    estimate = float(np.interp(deadline, q, p))
    return round(estimate / 0.05) * 0.05


def predict_model_bundle(bundle, summary):
    """Predict log-ratio quantiles from the validation-selected model bundle."""
    x = np.asarray(summary, dtype=np.float32).reshape(1, -1)
    if bundle["kind"] == "hgb":
        raw = np.column_stack([model.predict(x) for model in bundle["models"]])[0]
    elif bundle["kind"] == "regressor":
        raw = np.asarray(bundle["model"].predict(x), dtype=float).reshape(-1)
    elif bundle["kind"] == "constant":
        raw = np.asarray(bundle["log_quantiles"], dtype=float)
    else:
        raise ValueError(f"Unknown selected model kind: {bundle.get('kind')}")
    return np.maximum.accumulate(raw)
