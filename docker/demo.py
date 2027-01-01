"""Headless demo: four MCPP planners, then deconfliction, each result checked independently."""
import os
import sys
import tempfile

import matplotlib.pyplot as plt
from lsmcpp.benchmark.instance import MCPP

import check_plan
import common

NAME, RATIO_ID, SEED = "floor_small", 5, 2


def main():
    ratio = 0.2 * RATIO_ID / 11
    base = MCPP.read_instance(f"data/instances/{NAME}.mcpp")
    mcpp = next(base.randomized_mutants([ratio], [SEED]))
    prob = common.Problem(mcpp, NAME, ratio, SEED)
    print(f"[demo] {NAME}, {100 * ratio:.1f} % removed, seed {SEED}: {mcpp.n} cells, "
          f"{mcpp.k} robots, lower bound {prob.bound:.1f}")
    sols, good = {}, True
    for name, planner in common.BASELINES.items():
        sols[name] = common.quiet(planner, mcpp)[0]
    sols["LS-MCPP"] = common.quiet(common.local_search, mcpp, min(sols["MFC"], sols["VOR"]), SEED, base.n)[0]
    for name, sol in sols.items():
        res = prob.check(sol)
        valid = res["steps_ok"] and not res["uncovered"] and res["cost_error"] < 1e-6
        good = good and valid
        print(f"[demo] {name:8s} makespan {sol.tau:6.1f} ({100 * (1 - sol.tau / sols['VOR'].tau):+5.1f} % "
              f"against VOR), covers all and cost confirmed: {valid}")
    best = sols["LS-MCPP"]
    good = good and best.tau == min(s.tau for s in sols.values())
    before = check_plan.conflicts([check_plan.schedule(p, prob.weights) for p in prob.paths(best)])
    print(f"[demo] LS-MCPP before deconfliction: {before[0]} cell overlaps, {before[1]} edge swaps")
    for name in common.LOW_LEVEL:
        plans, secs = common.quiet(common.deconflict, mcpp, best, name, 120)
        if plans is None:
            print(f"[demo] PBS + {name}: no solution")
            good = good and name != "ADA"
            continue
        res = check_plan.check_plans(plans, prob.roots, prob.free, prob.weights)
        good = good and not any(res[k] for k in ("overlaps", "swaps", "bad_steps", "too_fast", "uncovered"))
        print(f"[demo] PBS + {name}: {secs:.2f} s, makespan {res['makespan']:.1f}, "
              f"{res['overlaps']} overlaps, {res['swaps']} swaps, {res['uncovered']} cells uncovered")
    out_dir = os.environ.get("OUT_DIR") or tempfile.mkdtemp()
    fig, axes = plt.subplots(1, len(sols), figsize=(18, 5), layout="constrained")
    for ax, (name, sol) in zip(axes, sols.items()):
        mcpp.draw_obstacles(ax)
        for i, path in enumerate(sol.Pi):
            ax.plot(*zip(*path), color=f"C{i}", lw=1.8, alpha=0.75)
            ax.plot(*mcpp.legacy_vertex(mcpp.R[i]), "*k", ms=12, mfc=f"C{i}", zorder=3)
        ax.set_title(f"{name}: makespan {sol.tau:.1f}")
        ax.set_aspect("equal")
        ax.set_axis_off()
    figure = os.path.join(out_dir, "ls_mcpp_demo.png")
    fig.savefig(figure, dpi=110)
    print(f"[demo] figure: {figure}")
    print(f"[demo] RESULT: {'PASS' if good else 'FAIL'}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
