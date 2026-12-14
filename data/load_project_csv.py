"""Load activity CSVs and guard the HGB model's supported graph family.

The CPM/Monte Carlo engine can represent general DAGs, but the 36-feature HGB
summary does not encode arbitrary graph topology. ML prediction is therefore
restricted to the exact generated multi-tower template family.
"""
import csv
from pathlib import Path
import numpy as np
from sim.generator import (
    Project, TYPE_NAMES, EXCAVATION, FOUNDATION, STRUCTURAL, MASONRY, MEP,
    PLASTER, FLOORING, FINISHING, FINISH, REL_HALF_RANGE,
    REFERENCE_WORKERS, build_project,
)
from sim.cpm import topological_sort

ALIASES = {
    "excavation": EXCAVATION, "foundation": FOUNDATION,
    "structural": STRUCTURAL, "rcc": STRUCTURAL,
    "masonry": MASONRY, "brickwork": MASONRY,
    "mep": MEP, "electrical and plumbing": MEP,
    "plaster": PLASTER, "plastering": PLASTER,
    "flooring": FLOORING, "tiling": FLOORING,
    "finishing": FINISHING, "painting and finishing": FINISHING,
}
SITE_TYPES = {EXCAVATION, FOUNDATION}


def _parse_number(value, field, task_id, default=None):
    if value is None or str(value).strip() == "":
        if default is not None:
            return default
        raise ValueError(f"Task {task_id}: missing {field}")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Task {task_id}: {field} must be numeric")
    if not np.isfinite(out):
        raise ValueError(f"Task {task_id}: {field} must be finite")
    return out


def load_project_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("CSV contains no activity rows")
    required = {"task_id", "activity_type", "planned_duration_days", "predecessors"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    ids = [str(r.get("task_id", "")).strip() for r in rows]
    if any(not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("task_id values must be non-empty and unique")
    idmap = {value: i for i, value in enumerate(ids)}

    parsed_types = []
    tower_labels = set()
    for row in rows:
        key = str(row.get("activity_type", "")).strip().lower()
        if key not in ALIASES:
            raise ValueError(f"Unknown activity_type '{key}'. Allowed: {', '.join(sorted(ALIASES))}")
        typ = ALIASES[key]
        parsed_types.append(typ)
        if typ not in SITE_TYPES:
            label = str(row.get("tower_id", "")).strip()
            if not label or label.lower() == "site":
                raise ValueError(f"Task {row['task_id']}: tower_id is required for floor-level activities")
            tower_labels.add(label)
    labels = sorted(tower_labels)
    tower_map = {label: i for i, label in enumerate(labels)}

    types, towers, floors, base, spread, workers, refs = [], [], [], [], [], [], []
    for row, typ in zip(rows, parsed_types):
        task_id = row["task_id"].strip()
        duration = _parse_number(row.get("planned_duration_days"), "planned_duration_days", task_id)
        if duration <= 0:
            raise ValueError(f"Task {task_id}: planned_duration_days must be positive")
        rel = _parse_number(row.get("duration_sigma"), "duration_sigma", task_id,
                             default=float(REL_HALF_RANGE[typ]))
        if rel < 0 or rel >= 1:
            raise ValueError(f"Task {task_id}: duration_sigma must be in [0, 1)")
        if typ in SITE_TYPES:
            tower_idx, floor_no = -1, -1
        else:
            label = str(row.get("tower_id", "")).strip()
            tower_idx = tower_map[label]
            floor_value = _parse_number(row.get("floor_no"), "floor_no", task_id)
            if floor_value < 1 or not float(floor_value).is_integer():
                raise ValueError(f"Task {task_id}: floor_no must be a positive integer")
            floor_no = int(floor_value) - 1  # internal representation is zero-based
        worker_value = _parse_number(row.get("workers_assigned"), "workers_assigned", task_id, default=0)
        if worker_value < 0 or not float(worker_value).is_integer():
            raise ValueError(f"Task {task_id}: workers_assigned must be a non-negative integer")
        types.append(typ)
        towers.append(tower_idx)
        floors.append(floor_no)
        base.append(duration)
        spread.append(rel)
        workers.append(int(worker_value))
        refs.append(int(REFERENCE_WORKERS[typ]))

    edges = []
    successors = [[] for _ in rows]
    seen_edges = set()
    for i, row in enumerate(rows):
        raw = str(row.get("predecessors") or "").replace("|", ";")
        for predecessor in [x.strip() for x in raw.split(";") if x.strip()]:
            if predecessor not in idmap:
                raise ValueError(f"Task {ids[i]} refers to unknown predecessor '{predecessor}'")
            u = idmap[predecessor]
            if u == i:
                raise ValueError(f"Task {ids[i]} cannot depend on itself")
            if (u, i) in seen_edges:
                raise ValueError(f"Duplicate precedence edge: {predecessor} -> {ids[i]}")
            seen_edges.add((u, i))
            edges.append((u, i))
            successors[u].append(i)

    finish = len(rows)
    for i, succ in enumerate(successors):
        # Generated template links every floor-level finishing activity to the
        # project finish sentinel, even where lane-continuity has a successor.
        if not succ or parsed_types[i] == FINISHING:
            edges.append((i, finish))
    names = ids + ["PROJECT_FINISH"]
    types.append(FINISH)
    towers.append(-1)
    floors.append(-1)
    base.append(0.0)
    spread.append(0.0)
    workers.append(0)
    refs.append(0)
    edge_array = np.asarray(edges, dtype=np.int64)
    topological_sort(list(range(len(names))), [tuple(x) for x in edge_array.tolist()])

    structural_floors = [floors[i] for i, typ in enumerate(types[:-1]) if typ == STRUCTURAL]
    params = {
        "n_towers": len(labels),
        "n_floors": (max(structural_floors) + 1) if structural_floors else 0,
        "project_type": "unspecified", "project_type_id": -1,
        "basements": -1, "podiums": -1, "working_days_per_week": 5,
        "formwork_sets": 0,
    }
    return Project(
        names, np.asarray(types), np.asarray(towers), np.asarray(floors),
        np.asarray(base), np.asarray(spread), np.zeros(len(names)),
        np.zeros(len(names)), np.asarray(workers), np.asarray(refs),
        edge_array, np.zeros(len(edge_array), dtype=np.int64), params,
    )


def _canonical_node_keys(project):
    keys = []
    for i, typ in enumerate(project.type_id):
        if typ == EXCAVATION:
            keys.append(("site", EXCAVATION))
        elif typ == FOUNDATION:
            keys.append(("site", FOUNDATION))
        elif typ == FINISH:
            keys.append(("finish",))
        else:
            keys.append(("activity", int(typ), int(project.tower[i]), int(project.floor[i])))
    if len(set(keys)) != len(keys):
        raise ValueError("CSV contains duplicate activity-type/tower/floor combinations")
    return keys


def validate_supported_generated_template(project):
    """Reject arbitrary DAGs that the HGB's summary-only features cannot encode."""
    n_towers = int(project.params.get("n_towers", 0))
    n_floors = int(project.params.get("n_floors", 0))
    if not 2 <= n_towers <= 4 or not 3 <= n_floors <= 10:
        raise ValueError("ML prediction requires the synthetic demo domain: 2-4 towers and 3-10 floors per tower")
    expected = build_project(n_towers, n_floors, {}, np.random.default_rng(0))
    actual_keys = _canonical_node_keys(project)
    expected_keys = _canonical_node_keys(expected)
    if set(actual_keys) != set(expected_keys):
        raise ValueError("CSV activities do not match the complete supported tower/floor activity template")
    actual_edges = {
        (actual_keys[int(u)], actual_keys[int(v)]) for u, v in project.edges.tolist()
    }
    expected_edges = {
        (expected_keys[int(u)], expected_keys[int(v)]) for u, v in expected.edges.tolist()
    }
    if actual_edges != expected_edges:
        raise ValueError(
            "CSV precedence graph differs from the supported generated template. "
            "The 36-feature HGB model is not validated for arbitrary DAG topology."
        )
    return True
