"""Simulator domain, reproducibility, and analytical Monte Carlo checks."""
import sys, os, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sim.generator import (
    build_project, cpm_duration, make_random_project, EXCAVATION, FOUNDATION,
    STRUCTURAL, MASONRY, MEP, PLASTER, FLOORING, FINISHING, FINISH,
    Project, NOMINAL_SCALE_TRAIN, RANGE_SCALE_TRAIN, RANGE_SCALE_STRESS,
)
from sim.monte_carlo import simulate


def test_synthetic_duration_bounds_and_shape():
    p = build_project(2, 3, {}, np.random.default_rng(1))
    assert p.params["n_towers"] == 2 and p.params["n_floors"] == 3
    assert np.all(p.duration_min >= 0)
    assert np.isclose(p.duration_min[p.type_id == STRUCTURAL].min(), 2)
    assert np.isclose(p.duration_max[p.type_id == STRUCTURAL].max(), 5)
    assert np.all((p.workers[p.type_id == STRUCTURAL] >= 4) & (p.workers[p.type_id == STRUCTURAL] <= 8))
    assert np.all((p.workers[p.type_id == MASONRY] >= 2) & (p.workers[p.type_id == MASONRY] <= 6))


def test_training_sampler_covers_public_synthetic_domain_and_augments_inputs():
    rng = np.random.default_rng(4)
    seen = set()
    for _ in range(300):
        p = make_random_project(rng)
        assert 2 <= p.params["n_towers"] <= 4
        assert 3 <= p.params["n_floors"] <= 10
        assert 0 <= p.params["basements"] <= 1
        assert np.all(np.asarray(p.params["nominal_scales"]) >= NOMINAL_SCALE_TRAIN[0])
        assert np.all(np.asarray(p.params["nominal_scales"]) <= NOMINAL_SCALE_TRAIN[1])
        assert np.all(np.asarray(p.params["range_scales"]) >= RANGE_SCALE_TRAIN[0])
        assert np.all(np.asarray(p.params["range_scales"]) <= RANGE_SCALE_TRAIN[1])
        seen.add((p.params["n_towers"], p.params["n_floors"]))
    assert len(seen) >= 13


def test_activity_sequence_without_shared_resource_arcs():
    p = build_project(4, 3, {}, np.random.default_rng(2))
    names = {name: i for i, name in enumerate(p.names)}
    edges = {tuple(e) for e in p.edges.tolist()}
    assert (names["SITE_EXCAVATION"], names["SITE_FOUNDATION"]) in edges
    assert (names["RCC_T1_F1"], names["MAS_T1_F1"]) in edges
    assert (names["MAS_T1_F1"], names["PLS_T1_F1"]) in edges
    assert (names["PLS_T1_F1"], names["MEP_T1_F1"]) in edges
    assert (names["MEP_T1_F1"], names["FLR_T1_F1"]) in edges
    assert (names["FLR_T1_F1"], names["FIN_T1_F1"]) in edges
    assert not any(int(et) == 1 for et in p.edge_type)


def test_mc_is_bounded_and_reproducible():
    p = build_project(2, 3, {}, np.random.default_rng(7))
    a = simulate(p, 200, np.random.default_rng(9))
    b = simulate(p, 200, np.random.default_rng(9))
    assert np.array_equal(a, b)
    assert np.all(a > 0)
    assert np.all(a <= cpm_duration(p) * 1.5)


def _manual_project(base, rel_half_range, edges):
    n_tasks = len(base)
    names = [f"A{i}" for i in range(n_tasks)] + ["FINISH"]
    types = np.asarray([EXCAVATION] * n_tasks + [FINISH])
    b = np.asarray(list(base) + [0.0], dtype=float)
    s = np.asarray(list(rel_half_range) + [0.0], dtype=float)
    all_edges = list(edges) + [(i, n_tasks) for i in range(n_tasks) if not any(u == i for u, _ in edges)]
    return Project(names, types, np.full(n_tasks+1, -1), np.full(n_tasks+1, -1),
                   b, s, np.zeros(n_tasks+1), np.zeros(n_tasks+1),
                   np.zeros(n_tasks+1, dtype=int), np.zeros(n_tasks+1, dtype=int),
                   np.asarray(all_edges, dtype=int), np.zeros(len(all_edges), dtype=int),
                   {"n_towers": 2, "n_floors": 14})


def test_parallel_uniform_max_matches_closed_form():
    # X,Y iid Uniform(10,15): E[max(X,Y)] = 10 + 2/3*(15-10) = 13.333...
    base = [12.5, 12.5]
    rel = [0.2, 0.2]
    project = _manual_project(base, rel, [])
    values = simulate(project, 100_000, np.random.default_rng(123))
    assert abs(values.mean() - (10 + 2*5/3)) < 0.025


def test_three_activity_chain_matches_closed_form_moments():
    # Three independent Uniform(9,12) activities in series:
    # mean = 3*10.5 = 31.5; variance = 3*(3^2/12) = 2.25.
    base = [10.5, 10.5, 10.5]
    rel = [3/21, 3/21, 3/21]
    project = _manual_project(base, rel, [(0, 1), (1, 2)])
    values = simulate(project, 120_000, np.random.default_rng(321))
    assert abs(values.mean() - 31.5) < 0.025
    assert abs(values.std(ddof=1) - 1.5) < 0.02


def test_stress_range_is_outside_training_augmentation():
    rng = np.random.default_rng(42)
    p_train = make_random_project(rng, "train")
    p_range = make_random_project(rng, "ood_range")
    p_high = make_random_project(rng, "high_size")
    p_combined = make_random_project(rng, "combined")
    assert 2 <= p_train.params["n_towers"] <= 4 and 3 <= p_train.params["n_floors"] <= 10
    assert np.all(np.asarray(p_train.params["range_scales"]) <= RANGE_SCALE_TRAIN[1])
    assert np.all(np.asarray(p_range.params["range_scales"]) >= RANGE_SCALE_STRESS[0])
    assert p_high.params["n_towers"] == 4 and p_high.params["n_floors"] in (9, 10)
    assert p_combined.params["n_towers"] == 4 and p_combined.params["n_floors"] in (9, 10)
    assert np.all(np.asarray(p_combined.params["range_scales"]) >= RANGE_SCALE_STRESS[0])


def test_tower_floor_validation():
    for t, f in [(1, 3), (5, 3), (2, 2), (2, 11)]:
        try:
            build_project(t, f, {}, np.random.default_rng(0))
        except ValueError:
            pass
        else:
            raise AssertionError("invalid size accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
