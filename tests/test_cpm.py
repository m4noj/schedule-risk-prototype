import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from sim.cpm import cpm, topological_sort

nodes = ["A", "B", "C", "D"]
edges = [("A", "C"), ("B", "C"), ("C", "D")]
d = {"A": 4, "B": 6, "C": 3, "D": 2}

def test_basic():
    start, finish, T = cpm(nodes, edges, d)
    assert start == {"A": 0, "B": 0, "C": 6, "D": 9}
    assert finish == {"A": 4, "B": 6, "C": 9, "D": 11}
    assert T == 11

def test_shorter_B_changes_critical_path():
    _, _, T = cpm(nodes, edges, {**d, "B": 2})   # now A (4) is the slower predecessor of C
    assert T == 9

def test_cycle_rejected():
    try:
        topological_sort(nodes, edges + [("D", "A")])
    except ValueError:
        return
    raise AssertionError("cycle was not rejected")

def test_three_floor_tower():
    n, e, dur = [], [], {}
    for k in (1, 2, 3):
        for t, days in (("col", 5), ("slab", 7), ("block", 4)):
            n.append(f"{t}{k}"); dur[f"{t}{k}"] = days
        e += [(f"col{k}", f"slab{k}"), (f"slab{k}", f"block{k}")]
        if k > 1:
            e += [(f"slab{k-1}", f"col{k}"), (f"block{k-1}", f"block{k}")]
    _, _, T = cpm(n, e, dur)
    assert T == 40

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
