"""Independent checks for LS-MCPP output. Uses plain cells, weights and times only, no lsmcpp code.

A cell is (col, row). Weights are {(cell_a, cell_b): w} with both directions present.
"""
from collections import defaultdict

TURN = 0.5  # cost of a 90 degree turn (paper, Sec. VII-A)
DIRS = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}
NORTH = 1
EPS = 1e-6


def free_cells(map_file, roots, removed=()):
    """Free cells of a .map file, less the removed ones, connected to some root."""
    with open(map_file, encoding="utf-8") as handle:
        rows = handle.read().split("\n")[4:]
    free = {(c, r) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch == "."} - set(removed)
    seen, stack = set(roots), list(roots)
    while stack:
        c, r = stack.pop()
        for dc, dr in DIRS:
            nxt = (c + dc, r + dr)
            if nxt in free and nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def adjacent(a, b):
    return (b[0] - a[0], b[1] - a[1]) in DIRS


def turn_cost(old, new):
    diff = abs(old - new) % 4
    return TURN * min(diff, 4 - diff)


def schedule(path, weights):
    """Timed states [(cell, t)] of a path: turn in place, then move."""
    heading, now, states = NORTH, 0.0, [(path[0], 0.0)]
    for a, b in zip(path, path[1:]):
        new = DIRS[(b[0] - a[0], b[1] - a[1])]
        turn = turn_cost(heading, new)
        if turn:
            now += turn
            states.append((a, now))
        now += weights[a, b]
        states.append((b, now))
        heading = new
    return states


def check_paths(paths, costs, roots, free, weights):
    """Coverage, adjacency, root and cost of the MCPP solution. A robot without work has an empty path."""
    used = [i for i, p in enumerate(paths) if p]
    paths, costs, roots = [paths[i] for i in used], [costs[i] for i in used], [roots[i] for i in used]
    steps_ok = all(adjacent(a, b) and (a, b) in weights for p in paths for a, b in zip(p, p[1:]))
    out = {"steps_ok": steps_ok, "uncovered": len(free - {c for p in paths for c in p}),
           "start_at_root": sum(p[0] == r for p, r in zip(paths, roots)),
           "start_near_root": sum(max(abs(p[0][0] - r[0]), abs(p[0][1] - r[1])) <= 1
                                  for p, r in zip(paths, roots)),
           "root_on_path": sum(r in p for p, r in zip(paths, roots)),
           "end_at_or_next_to_start": sum(p[-1] == p[0] or adjacent(p[-1], p[0]) for p in paths)}
    if steps_ok:
        mine = [schedule(p, weights)[-1][1] for p in paths]
        out["cost_error"] = max(abs(m - c) for m, c in zip(mine, costs))
        out["makespan"] = max(mine)
    return out


def lower_bound(free, roots, weights):
    """Each non-root cell must be entered once, at least over its cheapest edge."""
    cheapest = defaultdict(lambda: float("inf"))
    for (_, b), w in weights.items():
        cheapest[b] = min(cheapest[b], w)
    return sum(cheapest[c] for c in free - set(roots)) / len(roots)


def conflicts(plans):
    """Pairs of robots holding one cell at the same time; a moving robot holds both cells.

    The last cell is held for ever. Returns (cell overlaps, edge swaps).
    """
    held, moves = defaultdict(list), defaultdict(list)
    for i, states in enumerate(plans):
        for (a, t0), (b, t1) in zip(states, states[1:]):
            for cell in {a, b}:
                held[cell].append((t0, t1, i))
            if a != b:
                moves[a, b].append((t0, t1, i))
        held[states[-1][0]].append((states[-1][1], float("inf"), i))
    overlaps, swaps = set(), set()
    for cell, spans in held.items():
        active = []
        for t0, t1, i in sorted(spans):
            active = [s for s in active if s[1] > t0 + EPS]
            overlaps.update((cell, min(i, j), max(i, j)) for _, _, j in active if j != i)
            active.append((t0, t1, i))
    for (a, b), spans in moves.items():
        for t0, t1, i in spans:
            swaps.update((min(a, b), max(a, b), min(i, j), max(i, j))
                         for s0, s1, j in moves.get((b, a), ())
                         if i != j and min(t1, s1) - max(t0, s0) > EPS)
    return len(overlaps), len(swaps)


def check_plans(plans, roots, free, weights):
    """Deconflicted plans: collisions, coverage, start/end, speed of every step."""
    bad = 0
    for states in plans:
        heading = NORTH
        for (a, t0), (b, t1) in zip(states, states[1:]):
            if a == b:
                bad += t1 < t0 - EPS
            elif (a, b) not in weights or t1 - t0 < weights[a, b] - EPS:
                bad += 1
            else:
                heading = DIRS[(b[0] - a[0], b[1] - a[1])]
    # total time of a robot must allow all its moves and turns
    slow = 0
    for states in plans:
        need, heading = 0.0, NORTH
        for (a, _), (b, _) in zip(states, states[1:]):
            if a != b and (a, b) in weights:
                new = DIRS[(b[0] - a[0], b[1] - a[1])]
                need += weights[a, b] + turn_cost(heading, new)
                heading = new
        slow += states[-1][1] < need - EPS
    overlaps, swaps = conflicts(plans)
    return {"overlaps": overlaps, "swaps": swaps, "bad_steps": bad, "too_fast": slow,
            "uncovered": len(free - {c for s in plans for c, _ in s}),
            "start_at_root": sum(s[0][0] == r for s, r in zip(plans, roots)),
            "makespan": max(s[-1][1] for s in plans)}
