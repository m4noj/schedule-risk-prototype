"""CSV round-trip, pseudo-site tower counting, and topology guard tests."""
import csv, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.load_project_csv import load_project_csv, validate_supported_generated_template
from data.build_dataset import graph_features
from sim.generator import build_project, TYPE_NAMES, FINISH


def write_generated_csv(project, path):
    preds = [[] for _ in range(project.n)]
    for u, v in project.edges.tolist():
        if project.type_id[v] != FINISH:
            preds[v].append(project.names[u])
    fields = ["task_id", "activity_type", "tower_id", "floor_no",
              "planned_duration_days", "workers_assigned", "predecessors", "duration_sigma"]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in range(project.finish_node):
            typ = int(project.type_id[i])
            tower_id = "site" if typ in (0, 1) else f"T{int(project.tower[i])+1}"
            floor_no = 0 if typ in (0, 1) else int(project.floor[i]) + 1
            writer.writerow({
                "task_id": project.names[i],
                "activity_type": TYPE_NAMES[typ],
                "tower_id": tower_id,
                "floor_no": floor_no,
                "planned_duration_days": float(project.base[i]),
                "workers_assigned": int(project.workers[i]),
                "predecessors": ";".join(preds[i]),
                "duration_sigma": float(project.sigma[i]),
            })


def test_generator_csv_feature_round_trip_and_site_not_counted_as_tower():
    project = build_project(2, 3, {}, np.random.default_rng(2))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "generated.csv"
        write_generated_csv(project, path)
        loaded = load_project_csv(path)
        assert loaded.params["n_towers"] == 2
        assert loaded.params["n_floors"] == 3
        assert validate_supported_generated_template(loaded)
        original_features = graph_features(project)[3]
        loaded_features = graph_features(loaded)[3]
        assert np.allclose(original_features, loaded_features, atol=1e-7)


def test_template_loads_and_modified_topology_is_rejected():
    path = ROOT / "data" / "templates" / "activity_schedule_template.csv"
    project = load_project_csv(path)
    assert validate_supported_generated_template(project)
    modified = load_project_csv(path)
    modified.edges = modified.edges[:-1]
    try:
        validate_supported_generated_template(modified)
    except ValueError:
        return
    raise AssertionError("modified DAG should not pass the HGB topology guard")


if __name__ == "__main__":
    test_generator_csv_feature_round_trip_and_site_not_counted_as_tower()
    test_template_loads_and_modified_topology_is_rejected()
    print("ok CSV input tests")
