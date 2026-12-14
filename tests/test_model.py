"""Feature schema and randomized-input diversity tests for public synthetic demo."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.build_dataset import N_FEATURES, N_SUMMARY, SUMMARY_FEATURE_NAMES, graph_features
from sim.generator import (
    build_project, make_random_project, ALL_SIZE_CONFIGS,
    TRAIN_CONFIGS, VALIDATION_CONFIGS, TEST_CONFIGS,
)
from models.inference import validate_project_domain


def test_feature_schema_and_topological_predecessors():
    rng = np.random.default_rng(11)
    project = make_random_project(rng)
    x, pred, levels, summary, cpm = graph_features(project)
    assert x.shape[1] == N_FEATURES == 13
    assert summary.shape == (N_SUMMARY,) == (36,)
    assert len(SUMMARY_FEATURE_NAMES) == 36
    assert cpm > 0
    for v in range(len(levels)):
        for u in pred[v]:
            if u >= 0:
                assert u < v and levels[u] < levels[v]


def test_metadata_not_predictive():
    a = build_project(3, 6, {"project_type": "residential", "basements": 0}, np.random.default_rng(99))
    b = build_project(3, 6, {"project_type": "commercial", "basements": 1}, np.random.default_rng(99))
    assert np.array_equal(graph_features(a)[3], graph_features(b)[3])


def test_configuration_partitions_are_disjoint_and_exhaustive():
    train, val, test = set(TRAIN_CONFIGS), set(VALIDATION_CONFIGS), set(TEST_CONFIGS)
    assert not train & val and not train & test and not val & test
    assert train | val | test == set(ALL_SIZE_CONFIGS)
    assert len(train) == 15 and len(val) == 4 and len(test) == 5


def test_inference_domain_guard_checks_declared_augmented_support():
    project = build_project(2, 3, {}, np.random.default_rng(2))
    summary = graph_features(project)[3]
    config = {"input_features": 36, "nominal_scale_training_range": [0.85, 1.15],
              "range_scale_training_range": [0.70, 1.30]}
    assert validate_project_domain(project, summary, config)
    try:
        validate_project_domain(project, summary[:-1], config)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong feature count accepted")
    ood = build_project(2, 3, {"range_scales": np.full(8, 1.5)}, np.random.default_rng(3))
    try:
        validate_project_domain(ood, graph_features(ood)[3], config)
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-training-range uncertainty input accepted")


def test_randomized_inputs_produce_distinct_feature_vectors():
    rng = np.random.default_rng(1234)
    features = np.vstack([graph_features(make_random_project(rng))[3] for _ in range(80)])
    assert np.unique(features, axis=0).shape[0] >= 78


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
