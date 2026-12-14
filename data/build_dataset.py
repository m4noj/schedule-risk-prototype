"""Build reproducible synthetic datasets for the public NirmanNet demo.
All input ranges are illustrative configuration choices, not observed data.
"""
from __future__ import annotations
import argparse, json, time, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from sim.generator import (
    make_random_project, cpm_duration, N_TYPES, N_REAL_TYPES, TYPE_NAMES,
    DURATION_MIN, DURATION_MAX, WORKER_MIN, WORKER_MAX, FORMWORK_SETS,
    NOMINAL_SCALE_TRAIN, RANGE_SCALE_TRAIN, RANGE_SCALE_STRESS,
    TRAIN_CONFIGS, VALIDATION_CONFIGS, TEST_CONFIGS, HIGH_SIZE_CONFIGS,
)
from sim.cpm import topological_sort
from sim.monte_carlo import simulate, TAUS

OUT = ROOT / "data" / "generated"
N_FEATURES = 13
N_SUMMARY = (N_TYPES - 1) * 4 + 4
SUMMARY_FEATURE_NAMES = [
    name for typ in TYPE_NAMES[:-1] for name in (
        f"{typ}_activity_count_over_100",
        f"{typ}_nominal_duration_sum_over_250",
        f"{typ}_relative_half_range_mean",
        f"{typ}_nominal_duration_max_over_20",
    )
] + ["tower_count_over_4", "floor_count_over_10", "log1p_cpm_over_7", "edge_count_over_1000"]


def graph_features(project):
    old = list(range(project.n))
    old_edges = [tuple(map(int, e)) for e in project.edges.tolist()]
    order = topological_sort(old, old_edges)
    remap = {u: i for i, u in enumerate(order)}
    edges = [(remap[u], remap[v]) for u, v in old_edges]
    preds = [[] for _ in order]
    for u, v in edges:
        if u >= v:
            raise RuntimeError("Non-topological edge after ordering")
        preds[v].append(u)
    types = project.type_id[order]
    onehot = np.eye(N_TYPES, dtype=np.float32)[types]
    base = project.base[order].astype(np.float32)
    spread = project.sigma[order].astype(np.float32)
    floor = np.maximum(project.floor[order], 0).astype(np.float32) / 10.0
    tower = np.maximum(project.tower[order], 0).astype(np.float32) / 4.0
    local = np.column_stack([base / 20.0, spread, floor, tower]).astype(np.float32)
    x = np.concatenate([onehot, local], axis=1)
    levels = np.zeros(len(order), dtype=np.int16)
    pmax = max(1, max(map(len, preds)))
    pred_idx = np.full((len(order), pmax), -1, dtype=np.int16)
    for i, ps in enumerate(preds):
        if ps:
            levels[i] = 1 + max(int(levels[u]) for u in ps)
            pred_idx[i, :len(ps)] = ps
    summary = []
    for typ in range(N_TYPES - 1):
        mask = types == typ
        b = base[mask]
        s = spread[mask]
        summary.extend([
            float(mask.sum()) / 100.0,
            float(b.sum()) / 250.0,
            float(s.mean()) if len(s) else 0.0,
            float(b.max()) / 20.0 if len(b) else 0.0,
        ])
    cpm = cpm_duration(project)
    summary.extend([
        project.params["n_towers"] / 4.0,
        project.params["n_floors"] / 10.0,
        np.log1p(cpm) / 7.0,
        len(edges) / 1000.0,
    ])
    summary = np.asarray(summary, dtype=np.float32)
    if x.shape[1] != N_FEATURES or summary.shape != (N_SUMMARY,):
        raise RuntimeError(f"Feature schema mismatch: node={x.shape}, summary={summary.shape}")
    return x, pred_idx, levels, summary, cpm


def make_record(rng, regime, n_sims, reference_sims=0):
    project = make_random_project(rng, regime)
    x, pred, levels, summary, cpm = graph_features(project)
    seed = int(rng.integers(0, 2**32 - 1))
    t0 = time.perf_counter()
    T = simulate(project, n_sims, np.random.default_rng(seed)).astype(np.float32)
    sim_seconds = time.perf_counter() - t0
    ref_q_days = np.full(len(TAUS), np.nan, dtype=np.float32)
    ref_cdf_at_knots = np.full(len(TAUS), np.nan, dtype=np.float32)
    ref_seconds = 0.0
    if reference_sims > 0:
        ref_seed = int(rng.integers(0, 2**32 - 1))
        tr = time.perf_counter()
        T_ref = simulate(project, reference_sims, np.random.default_rng(ref_seed))
        ref_q_days = np.quantile(T_ref, TAUS).astype(np.float32)
        ref_cdf_at_knots = np.asarray([(T_ref <= d).mean() for d in ref_q_days], dtype=np.float32)
        ref_seconds = time.perf_counter() - tr
    workers_by_type = []
    for typ in [2, 3, 5, 6]:
        vals = project.workers[(project.type_id == typ) & (project.workers > 0)]
        workers_by_type.extend((int(vals.min()), int(vals.max())) if len(vals) else (0, 0))
    augmentation = np.asarray(
        project.params["nominal_scales"] + project.params["range_scales"], dtype=np.float32
    )
    return {
        "x": x, "pred": pred, "levels": levels, "summary": summary,
        "n_nodes": len(x), "cpm": float(cpm), "T": T,
        "y": np.log(np.maximum(T, 1e-8) / max(cpm, 1e-8)).astype(np.float32),
        "reference_q_days": ref_q_days,
        "reference_cdf_at_knots": ref_cdf_at_knots,
        "sim_seconds": sim_seconds, "reference_sim_seconds": ref_seconds,
        "reference_sims": int(reference_sims),
        "n_towers": project.params["n_towers"],
        "n_floors": project.params["n_floors"],
        "project_type_id": project.params["project_type_id"],
        "basements": project.params["basements"],
        "workers_summary": np.asarray(workers_by_type, dtype=np.int16),
        "augmentation": augmentation,
    }


def pack_records(records, path):
    n = len(records)
    max_nodes = max(r["n_nodes"] for r in records)
    max_pred = max(r["pred"].shape[1] for r in records)
    ns = len(records[0]["T"])
    x = np.zeros((n, max_nodes, N_FEATURES), np.float32)
    pred = np.full((n, max_nodes, max_pred), -1, np.int16)
    levels = np.full((n, max_nodes), -1, np.int16)
    summary = np.zeros((n, N_SUMMARY), np.float32)
    n_nodes = np.zeros(n, np.int16)
    cpm = np.zeros(n, np.float32)
    T = np.zeros((n, ns), np.float32)
    reference_q_days = np.full((n, len(TAUS)), np.nan, np.float32)
    reference_cdf_at_knots = np.full((n, len(TAUS)), np.nan, np.float32)
    sim_seconds = np.zeros(n, np.float32)
    reference_sim_seconds = np.zeros(n, np.float32)
    metadata = np.zeros((n, 5), np.float32)
    workforce_summary = np.zeros((n, 8), np.int16)
    augmentation = np.zeros((n, 2*N_REAL_TYPES), np.float32)
    reference_sims_array = np.zeros(n, dtype=np.int32)
    for i, r in enumerate(records):
        nn = r["n_nodes"]
        x[i, :nn] = r["x"]
        pred[i, :nn, :r["pred"].shape[1]] = r["pred"]
        levels[i, :nn] = r["levels"]
        summary[i] = r["summary"]
        n_nodes[i] = nn
        cpm[i] = r["cpm"]
        T[i] = r["T"]
        reference_q_days[i] = r["reference_q_days"]
        reference_cdf_at_knots[i] = r["reference_cdf_at_knots"]
        sim_seconds[i] = r["sim_seconds"]
        reference_sim_seconds[i] = r["reference_sim_seconds"]
        workforce_summary[i] = r["workers_summary"]
        augmentation[i] = r["augmentation"]
        reference_sims_array[i] = r["reference_sims"]
        metadata[i] = [r["n_towers"], r["n_floors"], r["project_type_id"], r["basements"], 1]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, x=x, pred=pred, levels=levels, summary=summary, n_nodes=n_nodes,
        cpm=cpm, T=T, y=np.log(np.maximum(T, 1e-8)/cpm[:, None]),
        reference_q_days=reference_q_days, reference_cdf_at_knots=reference_cdf_at_knots,
        sim_seconds=sim_seconds,
        reference_sim_seconds=reference_sim_seconds, reference_sims=reference_sims_array, metadata=metadata,
        workforce_summary=workforce_summary, augmentation=augmentation,
        taus=TAUS.astype(np.float32),
    )
    unique = int(np.unique(summary, axis=0).shape[0])
    return {
        "projects": n, "unique_feature_vectors": unique,
        "max_nodes": int(max_nodes), "simulations_per_project": ns,
        "reference_quantile_simulations_per_project": int(records[0]["reference_sims"]),
        "file": path.name, "size_mb": round(path.stat().st_size/1e6, 2),
        "mean_sim_seconds": round(float(sim_seconds.mean()), 5),
        "mean_reference_sim_seconds": round(float(reference_sim_seconds.mean()), 5),
        "tower_range": [int(metadata[:, 0].min()), int(metadata[:, 0].max())],
        "floor_range": [int(metadata[:, 1].min()), int(metadata[:, 1].max())],
    }


def generate_split(name, regime, n_projects, n_sims, seed, reference_sims=0):
    rng = np.random.default_rng(seed)
    records = [make_record(rng, regime, n_sims, reference_sims) for _ in range(n_projects)]
    return pack_records(records, OUT/f"{name}.npz")


def _base_manifest(seed, reference_sims, generation_config=None):
    return {
        "version": "public-demo-1.0",
        "provenance": "Entirely synthetic data generated by this repository; no external observations are used.",
        "seed": seed,
        "generation_config": generation_config or {},
        "feature_count": N_SUMMARY,
        "summary_feature_names": SUMMARY_FEATURE_NAMES,
        "node_feature_count": N_FEATURES,
        "activity_types": TYPE_NAMES,
        "predictive_features": "32 activity-type summary features + tower count + floor count + log CPM + edge count",
        "metadata_columns": ["n_towers", "n_floors", "project_type_id", "basements", "podiums"],
        "illustrative_duration_bounds_days": {
            "excavation": [3, 7], "foundation": [5, 10], "structural": [2, 5],
            "masonry": [1, 3], "mep": [1, 3], "plaster": [1, 3],
            "flooring": [1, 2], "finishing": [1, 2]
        },
        "synthetic_augmentation": {
            "nominal_multiplier_range": list(NOMINAL_SCALE_TRAIN),
            "uncertainty_half_range_multiplier_training": list(RANGE_SCALE_TRAIN),
            "uncertainty_half_range_multiplier_stress": list(RANGE_SCALE_STRESS),
            "interpretation": "Researcher-selected synthetic sensitivity ranges; not empirical construction estimates."
        },
        "project_ranges": {"towers": [2, 4], "floors_per_tower": [3, 10]},
        "tower_floor_configuration_partitions": {
            "train": [list(x) for x in TRAIN_CONFIGS],
            "validation": [list(x) for x in VALIDATION_CONFIGS],
            "test_id": [list(x) for x in TEST_CONFIGS],
            "high_size_slice": [list(x) for x in HIGH_SIZE_CONFIGS],
        },
        "split_definitions": {
            "train": "Training configurations from the public synthetic domain.",
            "validation": "Whole tower/floor configurations held apart for model selection.",
            "test_id": "Whole configurations held apart for final in-domain evaluation.",
            "test_high_size": "Upper-size tail slice within the declared synthetic domain.",
            "test_ood_range": "Uncertainty multipliers outside the training augmentation interval.",
            "test_combined": "Upper-size tail slice combined with wider uncertainty multipliers."
        },
        "simulation": {
            "duration_distribution": "Independent uniform durations over generated lower and upper bounds.",
            "reference_quantile_sims": reference_sims,
            "reference_quantile_note": "Independent finite Monte Carlo reference estimates, not exact ground truth."
        },
        "assumptions": {
            "activity_network": "Simplified, repeated floor-level sequence with site-level excavation and foundation.",
            "duration_distribution": "Independent uniform sampling; a modelling assumption.",
            "resource_constraints": "No shared-resource or resource-constrained scheduling model is implemented.",
            "workforce": "Synthetic metadata only; it does not alter activity productivity.",
            "weather_procurement_and_rework": "Not simulated.",
            "scope": "Illustrative core activity network only; not end-to-end building delivery or possession."
        },
        "splits": [],
    }


def _manifest_entry(name, path, seed):
    with np.load(path) as z:
        metadata = z["metadata"]
        info = {
            "projects": int(len(metadata)),
            "unique_feature_vectors": int(np.unique(z["summary"], axis=0).shape[0]),
            "max_nodes": int(z["n_nodes"].max()),
            "simulations_per_project": int(z["T"].shape[1]),
            "reference_quantile_simulations_per_project": int(z["reference_sims"].max()),
            "file": path.name,
            "size_mb": round(path.stat().st_size/1e6, 2),
            "mean_sim_seconds": round(float(z["sim_seconds"].mean()), 5),
            "mean_reference_sim_seconds": round(float(z["reference_sim_seconds"].mean()), 5),
            "tower_range": [int(metadata[:, 0].min()), int(metadata[:, 0].max())],
            "floor_range": [int(metadata[:, 1].min()), int(metadata[:, 1].max())],
            "seed": int(seed),
        }
    return info


def main():
    p = argparse.ArgumentParser(description="Build public synthetic NirmanNet datasets")
    p.add_argument("--train", type=int, default=200)
    p.add_argument("--val", type=int, default=40)
    p.add_argument("--test-id", type=int, default=40)
    p.add_argument("--test-high-size", type=int, default=40)
    p.add_argument("--test-ood-range", type=int, default=40)
    p.add_argument("--test-combined", type=int, default=40)
    p.add_argument("--train-sims", type=int, default=64)
    p.add_argument("--val-sims", type=int, default=128)
    p.add_argument("--test-sims", type=int, default=500)
    p.add_argument("--reference-sims", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2026)
    split_names = ["train", "validation", "test_id", "test_high_size", "test_ood_range", "test_combined"]
    p.add_argument("--only", nargs="+", choices=split_names, default=None,
                   help="Generate only named splits; useful for resuming an interrupted build")
    a = p.parse_args()
    for name, value in vars(a).items():
        if name not in {"seed", "only"} and value < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    specs = [
        ("train", "train", a.train, a.train_sims, a.seed+1, 0),
        ("validation", "validation", a.val, a.val_sims, a.seed+2, 0),
        ("test_id", "test_id", a.test_id, a.test_sims, a.seed+3, a.reference_sims),
        ("test_high_size", "high_size", a.test_high_size, a.test_sims, a.seed+4, a.reference_sims),
        ("test_ood_range", "ood_range", a.test_ood_range, a.test_sims, a.seed+5, a.reference_sims),
        ("test_combined", "combined", a.test_combined, a.test_sims, a.seed+6, a.reference_sims),
    ]
    selected = set(a.only or split_names)
    specs = [spec for spec in specs if spec[0] in selected]
    manifest_path = OUT / "manifest.json"
    if a.only and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("version") != "public-demo-1.0" or manifest.get("seed") != a.seed:
                raise ValueError("Existing manifest uses a different version/seed")
        except Exception as exc:
            raise SystemExit(f"Cannot resume from existing manifest: {exc}")
    else:
        generation_config = {
            "train_projects": a.train, "validation_projects": a.val,
            "test_projects_per_split": {"test_id": a.test_id, "test_high_size": a.test_high_size,
                                         "test_ood_range": a.test_ood_range, "test_combined": a.test_combined},
            "primary_simulations_per_project": {"train": a.train_sims, "validation": a.val_sims,
                                                   "test": a.test_sims},
            "reference_simulations_per_test_project": a.reference_sims,
        }
        manifest = _base_manifest(a.seed, a.reference_sims, generation_config)
    expected_generation_config = {
        "train_projects": a.train, "validation_projects": a.val,
        "test_projects_per_split": {"test_id": a.test_id, "test_high_size": a.test_high_size,
                                     "test_ood_range": a.test_ood_range, "test_combined": a.test_combined},
        "primary_simulations_per_project": {"train": a.train_sims, "validation": a.val_sims,
                                               "test": a.test_sims},
        "reference_simulations_per_test_project": a.reference_sims,
    }
    if manifest.get("generation_config") != expected_generation_config:
        raise SystemExit("Resume settings do not match the existing manifest. Reuse the original sample counts and simulation settings.")
    existing = {item["file"]: item for item in manifest.get("splits", [])}
    for name, regime, n_projects, n_sims, split_seed, ref_sims in specs:
        print(f"Generating {name}: {n_projects} projects x {n_sims} simulations; reference={ref_sims}", flush=True)
        start = time.perf_counter()
        generate_split(name, regime, n_projects, n_sims, split_seed, ref_sims)
        info = _manifest_entry(name, OUT/f"{name}.npz", split_seed)
        info["wall_seconds"] = round(time.perf_counter()-start, 2)
        existing[info["file"]] = info
        manifest["splits"] = [existing[k] for k in sorted(existing)]
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(json.dumps(info, indent=2), flush=True)
    print("Datasets and manifest generated in", OUT)


if __name__ == "__main__":
    main()
