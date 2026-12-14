"""Vectorised Monte Carlo simulator for synthetic bounded durations."""
import numpy as np
from .cpm import topological_sort
TAUS=np.linspace(0.1,0.9,9)

def simulate(project,n_sims,rng):
    if int(n_sims)!=n_sims or n_sims<1: raise ValueError("n_sims must be a positive integer")
    N=project.n; edges=[tuple(e) for e in project.edges.tolist()]
    preds=[[] for _ in range(N)]
    for u,v in edges: preds[v].append(u)
    order=topological_sort(list(range(N)),edges)
    lo=project.duration_min[:,None]; hi=project.duration_max[:,None]
    # Each task's execution duration is sampled within its synthetic
    # range. Uniformity is a transparent baseline assumption, not measured data.
    D=rng.uniform(lo,hi,size=(N,n_sims))
    finish=np.zeros((N,n_sims),dtype=np.float64)
    for v in order:
        start=finish[preds[v]].max(axis=0) if preds[v] else 0.0
        finish[v]=start+D[v]
    return finish[project.finish_node]

def quantiles(T): return np.quantile(T,TAUS)
