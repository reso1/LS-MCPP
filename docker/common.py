"""Glue between the lsmcpp package and the independent checks."""
import contextlib
import copy
import io
import math
import os
import time

import numpy as np
from lsmcpp.conflict_solver.high_level_planner import PBS
from lsmcpp.conflict_solver.low_level_planner import (
    AdaptiveApproach, ChainingApproach, HeurType, HolisticApproach)
from lsmcpp.local_search import LocalSearchMCPP
from lsmcpp.planners import MFC_planner, MSTCStar_planner, Voronoi_planner
from lsmcpp.pool import PoolType, PrioType, SampleType

import check_plan

BASELINES = {"VOR": Voronoi_planner, "MFC": MFC_planner, "MSTC*": MSTCStar_planner}
LOW_LEVEL = {"CHA": ChainingApproach, "MLA": HolisticApproach, "ADA": AdaptiveApproach}


class Problem:
    """Instance as plain cells and weights."""

    def __init__(self, mcpp, name, ratio, seed):
        """The large maps have one file per mutation; the others are cut at run time."""
        map_file, removed = f"data/gridmaps/{name}/{ratio:.3f}-{seed}.map", ()
        if not os.path.exists(map_file):
            map_file, removed = f"data/gridmaps/{name}.map", map(tuple, mcpp.static_obstacles)
        self.mcpp = mcpp
        pos = {v: tuple(mcpp.G.nodes[v]["pos"]) for v in mcpp.G.nodes}
        self.roots = [pos[r] for r in mcpp.R]
        self.free = check_plan.free_cells(map_file, self.roots, removed)
        self.weights = {}
        for u, v, w in mcpp.G.edges(data="weight"):
            self.weights[pos[u], pos[v]] = self.weights[pos[v], pos[u]] = w
        self.bound = check_plan.lower_bound(self.free, self.roots, self.weights)

    @staticmethod
    def cell(p):
        return int(round(2 * p[0] + 0.5)), int(round(2 * p[1] + 0.5))

    def paths(self, sol):
        return [[self.cell(p) for p in pi] for pi in sol.Pi]

    def check(self, sol):
        return check_plan.check_paths(self.paths(sol), sol.costs, self.roots, self.free, self.weights)


def quiet(func, *args, **kwargs):
    """Run func without its console output; return (result, seconds)."""
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        out = func(*args, **kwargs)
    return out, time.perf_counter() - start


def local_search(mcpp, init, seed, num_cells=None):
    """LS-MCPP (+VO) with the settings of the authors' exp_runner.py (commit 66bd103).

    num_cells is |V| of the map before removal, as in that script.
    """
    iters = int(1000 * math.sqrt((num_cells or mcpp.n) / mcpp.k))
    planner = LocalSearchMCPP(mcpp, init.copy(), PrioType.CompositeHeur,
                              PoolType.VertexEdgewise, verbose=False)
    return planner.run(M=iters, S=iters // 20, alpha=np.exp(np.log(0.2) / iters), gamma=0.01,
                       sample_type=SampleType.RouletteWheel, seed=seed)[0]


def deconflict(mcpp, sol, name, limit, nodes="default"):
    """PBS with one of the three low-level planners; None if it fails."""
    solver = PBS(mcpp, LOW_LEVEL[name](mcpp, HeurType.TrueDist), runtime_limit=limit,
                 num_max_nodes_explored_per_goal_limit=nodes)
    plans = solver.run(copy.deepcopy(sol))
    if plans is None:
        return None
    return [[(Problem.cell(s.pos), s.time) for s in p.states] for p in plans]
