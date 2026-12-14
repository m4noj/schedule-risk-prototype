from collections import deque


def topological_sort(nodes, edges):
    """Kahn's algorithm: repeatedly pick tasks whose predecessors are all done."""
    waiting_on = {v: 0 for v in nodes}      # how many predecessors each task still waits for
    successors = {v: [] for v in nodes}
    for u, v in edges:                      # edge (u, v): v cannot start until u finishes
        successors[u].append(v)
        waiting_on[v] += 1

    ready = deque(v for v in nodes if waiting_on[v] == 0)
    order = []
    while ready:
        u = ready.popleft()
        order.append(u)
        for v in successors[u]:
            waiting_on[v] -= 1
            if waiting_on[v] == 0:
                ready.append(v)

    if len(order) != len(nodes):
        raise ValueError("Cycle detected: not a valid project (not a DAG)")
    return order


def cpm(nodes, edges, durations):
    """Earliest start / finish of every task, and the project duration."""
    order = topological_sort(nodes, edges)
    preds = {v: [] for v in nodes}
    for u, v in edges:
        preds[v].append(u)

    start, finish = {}, {}
    for v in order:
        start[v] = max((finish[u] for u in preds[v]), default=0)   # wait for the slowest predecessor
        finish[v] = start[v] + durations[v]
    return start, finish, max(finish.values())


if __name__ == "__main__":
    nodes = ["A", "B", "C", "D"]
    edges = [("A", "C"), ("B", "C"), ("C", "D")]
    durations = {"A": 4, "B": 6, "C": 3, "D": 2}
    start, finish, T = cpm(nodes, edges, durations)
    print("start :", start)
    print("finish:", finish)
    print("project duration:", T)
