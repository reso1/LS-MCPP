"""Planners and deconfliction on one instance group, with the settings of the authors' exp_runner.py (66bd103).

Example: python docker/benchmark.py floor_small --ratios 0 1 2 3 4 5 6 7 8 9 10 11 --seeds 0 1 2 --jobs 3
Removal ratio = 0.2 * index / 11. Every result is checked by check_plan.py. OUT_DIR keeps one JSON file per instance.
"""
import argparse
import json
import multiprocessing
import os
import sys

import numpy as np
from lsmcpp.benchmark.instance import MCPP

import check_plan
import common

RATIOS = np.linspace(0, 0.2, 12)


def run(task):
    """One instance: the baselines, LS-MCPP, and PBS with each low-level planner."""
    name, ratio_id, seed, args = task
    ratio = RATIOS[ratio_id]
    base = MCPP.read_instance(f"data/instances/{name}.mcpp")
    mcpp = next(base.randomized_mutants([ratio], [seed]))
    prob = common.Problem(mcpp, name, ratio, seed)
    out = {"name": name, "ratio_id": ratio_id, "seed": seed, "bound": prob.bound, "roots": prob.roots,
           "free": sorted(prob.free), "weights": [[*a, *b, w] for (a, b), w in prob.weights.items()],
           "tau": {}, "valid": {}, "seconds": {}, "paths": {}, "plans": {}}
    sols = {}
    planners = dict(common.BASELINES)
    if not args.baselines_only:
        planners["LS-MCPP"] = lambda m: common.local_search(m, min(sols["MFC"], sols["VOR"]), seed, base.n)
    for key, planner in planners.items():
        sols[key], out["seconds"][key] = common.quiet(planner, mcpp)
        res = prob.check(sols[key])
        out["tau"][key] = float(sols[key].tau)
        out["paths"][key] = prob.paths(sols[key])
        out["valid"][key] = bool(res["steps_ok"] and not res["uncovered"] and res["cost_error"] < 1e-6)
    for key in () if args.baselines_only else args.low_level:
        plans, out["seconds"][key] = common.quiet(common.deconflict, mcpp, sols["LS-MCPP"], key, args.limit)
        out["plans"][key] = plans
        if plans is not None:
            res = check_plan.check_plans(plans, prob.roots, prob.free, prob.weights)
            out["tau"][key] = float(res["makespan"])
            out["valid"][key] = not any(res[k] for k in ("overlaps", "swaps", "bad_steps", "too_fast", "uncovered"))
    if os.environ.get("OUT_DIR"):
        with open(os.path.join(os.environ["OUT_DIR"], f"{name}-{ratio_id}-{seed}.json"), "w") as handle:
            json.dump(out, handle)
    return {k: out[k] for k in ("ratio_id", "seed", "tau", "valid", "seconds")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("--ratios", type=int, nargs="+", default=list(range(12)))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--limit", type=float, default=240, help="time limit of PBS in seconds")
    parser.add_argument("--low-level", nargs="*", default=list(common.LOW_LEVEL), choices=list(common.LOW_LEVEL))
    parser.add_argument("--baselines-only", action="store_true")
    args = parser.parse_args()
    tasks = [(args.name, r, s, args) for r in args.ratios for s in args.seeds]
    rows = []
    with multiprocessing.Pool(args.jobs, maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(run, tasks, chunksize=1):
            rows.append(row)
            print(f"{args.name} {row['ratio_id']:2d}-{row['seed']:<2d} "
                  + " ".join(f"{k} {v:.1f}{'' if row['valid'][k] else ' NOT VALID'} ({row['seconds'][k]:.1f} s)"
                             for k, v in row["tau"].items()))
    print(f"{args.name}: {len(rows)} instances, mean makespan reduction against VOR")
    for key in rows[0]["tau"]:
        if key in common.LOW_LEVEL:
            continue
        print(f"  {key:8s} {100 * np.mean([1 - r['tau'][key] / r['tau']['VOR'] for r in rows]):5.1f} %")
    for key in () if args.baselines_only else args.low_level:
        done = [r for r in rows if key in r["tau"]]
        more = [100 * (r["tau"][key] / r["tau"]["LS-MCPP"] - 1) for r in done]
        print(f"  PBS + {key}: {len(done)} of {len(rows)} solved, makespan {np.mean(more) if more else 0:+.2f} %")
    valid = all(v for r in rows for v in r["valid"].values())
    print(f"  all results valid: {valid}")
    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main())
