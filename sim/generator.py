"""Synthetic multi-tower activity-network generator for an educational demo.

Every duration bound and network size below is an illustrative modelling
choice."""
from dataclasses import dataclass
import numpy as np
from .cpm import cpm

(EXCAVATION, FOUNDATION, STRUCTURAL, MASONRY, MEP, PLASTER,
 FLOORING, FINISHING, FINISH) = range(9)
TYPE_NAMES = ["excavation", "foundation", "structural", "masonry", "mep",
              "plaster", "flooring", "finishing", "finish"]
N_TYPES = len(TYPE_NAMES)
N_REAL_TYPES = N_TYPES - 1

# Illustrative synthetic bounds (simulated days), selected only for this demo.
# They are deliberately generic and must not be interpreted as industry benchmarks.
DURATION_MIN = np.array([3, 5, 2, 1, 1, 1, 1, 1, 0], dtype=np.float32)
DURATION_MAX = np.array([7, 10, 5, 3, 3, 3, 2, 2, 0], dtype=np.float32)
BASE_DAYS = (DURATION_MIN + DURATION_MAX) / 2.0
REL_HALF_RANGE = np.divide(DURATION_MAX-DURATION_MIN, 2*np.maximum(BASE_DAYS, 1),
                           out=np.zeros_like(BASE_DAYS), where=BASE_DAYS > 0)
REFERENCE_WORKERS = np.array([0, 0, 6, 4, 0, 3, 3, 0, 0], dtype=np.int16)
WORKER_MIN = np.array([0, 0, 4, 2, 0, 2, 2, 0, 0], dtype=np.int16)
WORKER_MAX = np.array([0, 0, 8, 6, 0, 5, 4, 0, 0], dtype=np.int16)
PRECEDENCE, FORMWORK = 0, 1
FORMWORK_SETS = 0  # no shared-resource constraint in this generic demo

# Researcher-selected synthetic augmentation ranges; not empirical distributions.
NOMINAL_SCALE_TRAIN = (0.85, 1.15)
RANGE_SCALE_TRAIN = (0.70, 1.30)
RANGE_SCALE_STRESS = (1.35, 1.70)

# Small, generic demo domain: 2-4 towers and 3-10 floors per tower.
ALL_SIZE_CONFIGS = [(t, f) for t in range(2, 5) for f in range(3, 11)]
VALIDATION_CONFIGS = [(2, 4), (2, 8), (3, 6), (4, 9)]
TEST_CONFIGS = [(2, 6), (3, 4), (3, 8), (4, 5), (4, 10)]
TRAIN_CONFIGS = [pair for pair in ALL_SIZE_CONFIGS
                 if pair not in set(VALIDATION_CONFIGS + TEST_CONFIGS)]
HIGH_SIZE_CONFIGS = [(4, 9), (4, 10)]


@dataclass
class Project:
    names: list
    type_id: np.ndarray
    tower: np.ndarray
    floor: np.ndarray
    base: np.ndarray
    sigma: np.ndarray                 # relative half-range; not Gaussian sigma
    weather: np.ndarray
    supplier: np.ndarray
    workers: np.ndarray
    reference_workers: np.ndarray
    edges: np.ndarray
    edge_type: np.ndarray
    params: dict

    @property
    def n(self): return len(self.names)

    @property
    def finish_node(self): return self.n - 1

    @property
    def crew_ratio(self):
        out = np.ones(self.n, dtype=np.float32)
        mask = self.reference_workers > 0
        out[mask] = self.workers[mask] / self.reference_workers[mask]
        return out

    @property
    def effective_base(self):
        # Workforce is synthetic metadata only; it does not alter productivity.
        return self.base.astype(np.float64)

    @property
    def duration_min(self): return np.maximum(0.0, self.base * (1.0-self.sigma))

    @property
    def duration_max(self): return self.base * (1.0+self.sigma)


def _scale_vector(value, name, default=1.0):
    if value is None:
        return np.full(N_REAL_TYPES, default, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(N_REAL_TYPES, float(arr), dtype=np.float64)
    if arr.shape != (N_REAL_TYPES,):
        raise ValueError(f"{name} must be a scalar or have {N_REAL_TYPES} values")
    if not np.isfinite(arr).all() or np.any(arr <= 0):
        raise ValueError(f"{name} values must be finite and positive")
    return arr


def build_project(n_towers, n_floors, params=None, rng=None):
    if not 2 <= int(n_towers) <= 4:
        raise ValueError("n_towers must be between 2 and 4")
    if not 3 <= int(n_floors) <= 10:
        raise ValueError("n_floors must be between 3 and 10")
    rng = rng if rng is not None else np.random.default_rng()
    params = dict(params or {})
    ptype = params.get("project_type", "residential")
    if ptype not in {"residential", "commercial"}:
        raise ValueError("project_type must be residential or commercial")
    basements = int(params.get("basements", rng.integers(0, 2)))
    if basements not in (0, 1):
        raise ValueError("below_grade_levels metadata must be 0 or 1")

    nominal_scales = _scale_vector(params.get("nominal_scales"), "nominal_scales")
    if params.get("range_scales") is not None:
        range_scales = _scale_vector(params.get("range_scales"), "range_scales")
    else:
        legacy_range_scale = float(params.get("duration_range_scale", 1.0))
        if not np.isfinite(legacy_range_scale) or legacy_range_scale <= 0:
            raise ValueError("duration_range_scale must be finite and positive")
        range_scales = np.full(N_REAL_TYPES, legacy_range_scale, dtype=np.float64)

    names, types, towers, floors, idx = [], [], [], [], {}

    def add(name, typ, tower=-1, floor=-1):
        idx[name] = len(names)
        names.append(name)
        types.append(typ)
        towers.append(tower)
        floors.append(floor)

    add("SITE_EXCAVATION", EXCAVATION)
    add("SITE_FOUNDATION", FOUNDATION)
    for t in range(n_towers):
        for f in range(n_floors):
            for typ, prefix in [(STRUCTURAL, "RCC"), (MASONRY, "MAS"), (MEP, "MEP"),
                                (PLASTER, "PLS"), (FLOORING, "FLR"), (FINISHING, "FIN")]:
                add(f"{prefix}_T{t+1}_F{f+1}", typ, t, f)
    add("PROJECT_FINISH", FINISH)

    edges, etypes = [], []

    def link(a, b, et=PRECEDENCE):
        edges.append((idx[a], idx[b]))
        etypes.append(et)

    link("SITE_EXCAVATION", "SITE_FOUNDATION")
    for t in range(n_towers):
        link("SITE_FOUNDATION", f"RCC_T{t+1}_F1")
        for f in range(n_floors):
            r = f"RCC_T{t+1}_F{f+1}"
            m = f"MAS_T{t+1}_F{f+1}"
            e = f"MEP_T{t+1}_F{f+1}"
            p = f"PLS_T{t+1}_F{f+1}"
            fl = f"FLR_T{t+1}_F{f+1}"
            fn = f"FIN_T{t+1}_F{f+1}"
            link(r, m)
            link(m, p)
            link(p, e)
            link(e, fl)
            link(fl, fn)
            link(fn, "PROJECT_FINISH")
            if f+1 < n_floors:
                link(r, f"RCC_T{t+1}_F{f+2}")
                # Successive trade lanes progress floor-by-floor.
                link(m, f"MAS_T{t+1}_F{f+2}")
                link(e, f"MEP_T{t+1}_F{f+2}")
                link(p, f"PLS_T{t+1}_F{f+2}")
                link(fl, f"FLR_T{t+1}_F{f+2}")
                link(fn, f"FIN_T{t+1}_F{f+2}")
            # No shared-resource arcs are imposed in this public demonstration.

    tid = np.asarray(types, dtype=np.int64)
    nominal_by_type = np.ones(N_TYPES, dtype=np.float64)
    range_by_type = np.ones(N_TYPES, dtype=np.float64)
    nominal_by_type[:N_REAL_TYPES] = nominal_scales
    range_by_type[:N_REAL_TYPES] = range_scales
    base = BASE_DAYS[tid].astype(np.float64) * nominal_by_type[tid]
    spread = REL_HALF_RANGE[tid].astype(np.float64) * range_by_type[tid]

    workers = np.zeros(len(tid), dtype=np.int16)
    for typ in range(N_TYPES):
        mask = tid == typ
        if WORKER_MAX[typ] > 0:
            workers[mask] = rng.integers(WORKER_MIN[typ], WORKER_MAX[typ]+1, size=int(mask.sum()))

    weather = np.zeros(len(tid), dtype=np.float64)
    supplier = np.zeros(len(tid), dtype=np.float64)
    tower_arr = np.asarray(towers, dtype=np.int16)
    floor_arr = np.asarray(floors, dtype=np.int16)
    params.update({
        "n_towers": int(n_towers), "n_floors": int(n_floors),
        "project_type": ptype, "project_type_id": int(ptype == "commercial"),
        "basements": basements, "podiums": 0, "working_days_per_week": 5,
        "formwork_sets": FORMWORK_SETS,
        "nominal_scales": nominal_scales.tolist(), "range_scales": range_scales.tolist(),
        "duration_scope_assumption": "illustrative site-level preamble followed by repeated floor-level work packages",
    })
    return Project(names, tid, tower_arr, floor_arr, base, spread, weather, supplier,
                   workers, REFERENCE_WORKERS[tid].copy(), np.asarray(edges, dtype=np.int64),
                   np.asarray(etypes, dtype=np.int64), params)


def sample_params(rng, regime="train"):
    """Sample project size and researcher-designed augmentation factors.

    Train, validation and test_id use disjoint tower/floor configuration sets.
    The high-size test is an upper-tail slice within the overall size envelope;
    the range and combined tests use uncertainty factors beyond the training
    augmentation support.
    """
    if regime == "train":
        choices = TRAIN_CONFIGS
    elif regime == "validation":
        choices = VALIDATION_CONFIGS
    elif regime == "test_id":
        choices = TEST_CONFIGS
    elif regime == "high_size":
        choices = HIGH_SIZE_CONFIGS
    elif regime in {"ood_range", "combined"}:
        choices = TRAIN_CONFIGS if regime == "ood_range" else HIGH_SIZE_CONFIGS
    else:
        raise ValueError(f"Unknown project regime: {regime}")
    choice_idx = int(rng.integers(0, len(choices)))
    n_towers, n_floors = choices[choice_idx]

    nominal_scales = rng.uniform(*NOMINAL_SCALE_TRAIN, size=N_REAL_TYPES)
    if regime in {"ood_range", "combined"}:
        range_scales = rng.uniform(*RANGE_SCALE_STRESS, size=N_REAL_TYPES)
    else:
        range_scales = rng.uniform(*RANGE_SCALE_TRAIN, size=N_REAL_TYPES)
    return {
        "n_towers": n_towers,
        "n_floors": n_floors,
        "project_type": "commercial" if rng.random() < 0.35 else "residential",
        "basements": int(rng.integers(0, 2)),
        "nominal_scales": nominal_scales,
        "range_scales": range_scales,
    }


def make_random_project(rng, regime="train"):
    p = sample_params(rng, regime)
    return build_project(p["n_towers"], p["n_floors"], p, rng)


def cpm_duration(project):
    nodes = list(range(project.n))
    edges = [tuple(e) for e in project.edges.tolist()]
    durations = {i: float(project.effective_base[i]) for i in nodes}
    return cpm(nodes, edges, durations)[2]
