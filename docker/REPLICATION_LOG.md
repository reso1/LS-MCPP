---
venue: TRO
year: 2025
repo: reso1__LS-MCPP
url: https://github.com/reso1/LS-MCPP
commit: c14045f
paper: "Large-Scale Multirobot Coverage Path Planning on Grids With Path Deconfliction"
languages: Python
ros: none
upstream_docker: none
replication_files: docker/Dockerfile, docker/Dockerfile.dockerignore, docker/check_plan.py, docker/common.py, docker/demo.py, docker/benchmark.py
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: "bundled instances; authors' result files downloaded for comparison (Google Drive, 1.27 GB)"
demo: "VOR, MFC, MSTC* and LS-MCPP on floor_small with 9.1 % of the cells removed, then PBS with CHA, MLA and ADA, every result checked by independent code, with a figure"
run_command: docker build -t osrr/reso1__ls-mcpp:demo . && docker run --rm --init osrr/reso1__ls-mcpp:demo
result: partial
result_detail: "LS-MCPP within 2.8 points of the authors' own makespan reductions in all 8 instance groups run; ADA solved 96/96, 0 conflicts in 278 plans; but the MSTC* baseline of HEAD is stronger than the published one (off by more than 5 points in 2 groups) and the 4 largest groups were not run, so 5 groups met the MCPP criterion, 6 were required"
fixes: "gurobipy left out (listed, never imported); psutil added (imported, not listed); ffmpeg added for the notebook video"
image_size: 1.08 GB
build_minutes: 2
work_minutes: 116
date: "2026-12-30"
---

## Summary
The released planners run without changes and LS-MCPP reproduces the authors' numbers closely: on the same mutated maps the
mean makespan reduction against VOR differs by 0 to 2.8 percentage points in the 8 groups run, and 49 of 96 makespans are
identical to the authors' files. The deconfliction results also agree. The label is **partial** by the criterion fixed
beforehand: 5 groups met the MCPP condition where 6 were required, because the MSTC* baseline in HEAD gives better
solutions than the published ones, and because the four largest groups did not fit in the time.

## Repository
Pure Python: ESTC, three baselines, local search, priority-based search (PBS) with three low-level planners, 12 maps and the
mutated instances of the six large maps. The experiment script `exp_runner.py` was removed after commit 66bd103 (2025-05-08).
The MIP baseline needs Gurobi, is not in HEAD, and is out of scope here (licence not accepted).

## Steps
1. Image built with `pip install --no-deps`; no module imports gurobipy. `data/data.zip`, which the notebooks unzip if a map
   is missing, does not exist, but no map they use is missing.
2. Both notebooks ran to the end as released. The first attempt at `demo.ipynb` was cut by my own 250 s limit; the second
   took 341 s, mostly for the two videos.
3. The authors' results (README link, `data.zip`) were downloaded anonymously and read in a container without network.
4. **A mistake of mine, corrected:** the first benchmark used M = 1000 |V|/k. The PDF text had lost a square root; the paper
   and `exp_runner.py` use M = 1000 sqrt(|V|/k). I noticed from the run times after 13 results, stopped, wrote a dated
   amendment and started again with the authors' settings (start from the better of MFC and VOR, search seed = mutation seed,
   PBS node limit "default"). Thresholds were not changed; the discarded results are kept (`out_wrongM`).
5. Benchmark: 2 processes, 93 min, load 3.2 to 4.1 on 8 threads (another job was running).

## Result
**Notebooks (C1): met.**

**Validity (C2): met, with three remarks.** 2109 solutions checked by my own code: all free cells covered, only steps between
adjacent cells, recomputed cost equal to the reported one, no makespan below the bound (sum of the cheapest entry edge of
each cell / k). Remarks: VOR and MFC tours start in a cell next to the root (at most one cell away), not at the root, though
every tour contains it; one VOR path of 3 cells ends 2 cells from its start (floor_large, 20 %, seed 4); in one more instance
(terrain_large, 20 %, seed 5) MSTC* returns an empty path for a robot, which stopped my checker. Run again apart, all cells
were covered there.

**MCPP (C3): met in 5 groups, 6 required.** Mean makespan reduction against VOR in %, this run / authors' files, same mutations:

| group | runs MFC, MSTC* | MFC | MSTC* | runs LS | LS-MCPP | authors, LS, all 144 | LS makespan / bound | C3 |
|---|---|---|---|---|---|---|---|---|
| floor_small | 36 | 8.2 / 8.2 | 19.5 / 16.2 | 36 | 31.5 / 31.0 | 33.2 | 1.76 | yes |
| terrain_small | 36 | 1.0 / 1.0 | 9.3 / 8.0 | 36 | 29.1 / 28.8 | 38.8 | 2.27 | yes |
| floor_medium | 144 | 12.8 / 12.6 | 31.8 / 28.4 | 8 | 39.9 / 39.8 | 38.5 | 1.71 | yes |
| terrain_medium | 144 | 10.0 / 10.0 | 28.8 / 28.4 | 8 | 30.8 / 31.5 | 35.4 | 2.34 | yes |
| floor_large | 144 | 18.1 / 18.1 | 35.2 / 29.6 | 3 | 44.4 / 44.1 | 39.1 | 2.13 | no, MSTC* 5.6 off |
| terrain_large | 143 | 29.9 / 29.9 | 30.2 / 28.9 | 3 | 49.8 / 47.0 | 42.9 | 2.54 | yes |
| ht_chantry | 1 | 16.9 / 16.9 | 36.7 / 27.7 | 1 | 25.7 / 25.7 | 42.1 | 2.32 | no |
| ost002d | 1 | 26.4 / 26.4 | 37.7 / 37.1 | 1 | 31.5 / 31.5 | 29.7 | 3.12 | no |

- VOR makespans are identical to the authors' in every run, so instances and cost model are the same as in the paper.
- LS-MCPP was the best planner in 91 of 96 runs. In the single ht_chantry and ost002d runs (seed 0, nothing removed) MSTC* was
  better; the authors' files show the same for these two instances. One seed says nothing about the group.
- HEAD's MSTC* is stronger than the published one. It now connects the pieces with a search that counts turns, where the
  paper-time code called `navigate` from a separate package (MSTC_Star). That is the likely cause, not proven: that
  function is not in this repository's history, so the old MSTC* could not be run.

**Deconfliction (C4): met in all 8 groups run.** Input: my LS-MCPP solutions.

| group | runs | robot pairs sharing a cell before | CHA | MLA | ADA | increase ADA, mean (authors, all) | time CHA / MLA / ADA |
|---|---|---|---|---|---|---|---|
| floor_small | 36 | 41 | 35 | 36 | 36 | 0.22 % (0.35) | 0.17 / 0.28 / 0.19 s |
| terrain_small | 36 | 124 | 35 | 36 | 36 | 0.83 % (0.87) | 0.36 / 0.53 / 0.39 s |
| floor_medium | 8 | 25 | 5 | 8 | 8 | 0.18 % (0.14) | 1.0 / 9.1 / 1.4 s |
| terrain_medium | 8 | 71 | 8 | 8 | 8 | 0.43 % (0.25) | 2.6 / 10.0 / 2.8 s |
| floor_large | 3 | 35 | 2 | 3 | 3 | 0.00 % (0.17) | 3.7 / 139 / 4.3 s |
| terrain_large | 3 | 36 | 3 | 3 | 3 | 0.00 % (0.13) | 5.1 / 48 / 5.7 s |
| ht_chantry | 1 | 28 | 0 | not run | 1 | 0.00 % (0.00) | - / - / 25 s |
| ost002d | 1 | 35 | 0 | not run | 1 | 0.00 % (0.01) | - / - / 42 s |

My collision checker (a moving robot holds both cells, the last cell is held for ever) found 0 shared cells, 0 edge swaps
and 0 uncovered cells in the 278 returned plans (CHA 88, MLA 94, ADA 96). Before deconfliction it found 395 shared cells
(cell and robot pair) and 23 edge swaps. No run reached its time limit. The order of the run times agrees with Table II.
Run times of LS-MCPP were 2.1 to 2.6 times the authors' on this older and loaded machine (for example 90 s against 39 s on
floor_medium), so they are not a comparison with Table I.

Demo output:
```
[demo] floor_small, 9.1 % removed, seed 2: 168 cells, 4 robots, lower bound 41.0
[demo] VOR      makespan  101.0 ( +0.0 % against VOR), covers all and cost confirmed: True
[demo] MFC      makespan   88.0 (+12.9 % against VOR), covers all and cost confirmed: True
[demo] MSTC*    makespan   78.0 (+22.8 % against VOR), covers all and cost confirmed: True
[demo] LS-MCPP  makespan   71.0 (+29.7 % against VOR), covers all and cost confirmed: True
[demo] LS-MCPP before deconfliction: 4 cell overlaps, 0 edge swaps
[demo] PBS + CHA: 0.16 s, makespan 72.5, 0 overlaps, 0 swaps, 0 cells uncovered
[demo] PBS + MLA: 0.36 s, makespan 72.5, 0 overlaps, 0 swaps, 0 cells uncovered
[demo] PBS + ADA: 0.19 s, makespan 72.5, 0 overlaps, 0 swaps, 0 cells uncovered
[demo] figure: /out/ls_mcpp_demo.png
[demo] RESULT: PASS
```

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/reso1__LS-MCPP.git
cd reso1__LS-MCPP
docker build -t osrr/reso1__ls-mcpp:demo .
docker run --rm --init osrr/reso1__ls-mcpp:demo
mkdir -p out && docker run --rm --init --user "$(id -u)" -e OUT_DIR=/out -v "$PWD/out:/out" osrr/reso1__ls-mcpp:demo   # keeps the figure
```

## Limitations / notes
- Reduced for time: LS-MCPP and PBS on 96 of 1728 instances (small: 12 ratios x 3 seeds; medium: 4 x 2; large: 3 x 1; ht_chantry
  and ost002d: 1 each). AR0205SR, AR0701SR, Shanghai2 and NewYork1 were not run at all.
- PBS limit 240 s (ht_chantry, ost002d: CHA 300 s, ADA 600 s) instead of 1 h.
- Not tested: MIP, LS(-VO), the single-robot ablation (Fig. 12), Figs. 13 and 16, the robot experiment, the quality of TMSTC*.
- The authors' solution files were used only for their makespans and times; their paths were not checked.

## Reviewer note (2026-12-30)
- Separately written checker on the 96 saved solutions and 278 deconflicted plans (CHA 88, MLA 94, ADA 96), counting a cell as held from the moment a robot leaves the previous cell until it reaches the next: 0 conflicts, 0 cells lost, no jumps. Control: with every second robot delayed by 3 time units, 166 of the 278 plans have conflicts. All 802 LS-MCPP tours close.
- The turn-aware path search used by HEAD's MSTC* came with commit cf0d3be (2025-12-12), after the paper, which fits the explanation given above for the stronger baseline.

## Test of this branch
Done on 2027-01-01 on a second computer (11th Gen Core i7, 3 cores, 16 GB, no GPU, no network in the container). The image is
built from `docker/Dockerfile`. New in this branch: `docker/benchmark.py`, and `check_plan.py` accepts an empty path of a robot.
The raw data of the first computer were not used.

- **Demo:** PASS, all makespans equal to the output above.
- **All 8 groups again**, the same 96 instances (small: 12 ratios x seeds 0-2; medium: ratio indices 0, 4, 7, 11 x seeds 0-1;
  large: 0, 6, 11 x seed 0; ht_chantry, ost002d: 0 x seed 0; ratio = 0.2 x index / 11), same settings, except a PBS limit of 600 s
  for CHA on the last two. The ratio indices were found from the means of the authors' files, which fit only this choice.

| group | runs | MFC | MSTC* | LS-MCPP | LS identical | CHA | MLA | ADA |
|---|---|---|---|---|---|---|---|---|
| floor_small | 36 | 8.2 / 8.2 | 19.5 / 16.2 | 31.7 / 31.0 | 26 | 35 | 36 | 36 |
| terrain_small | 36 | 1.0 / 1.0 | 9.3 / 8.0 | 29.1 / 28.8 | 17 | 35 | 36 | 36 |
| floor_medium | 8 | 9.6 / 9.6 | 31.6 / 27.9 | 40.0 / 39.8 | 1 | 5 | 8 | 8 |
| terrain_medium | 8 | 5.3 / 5.3 | 24.5 / 22.6 | 30.8 / 31.5 | 0 | 8 | 8 | 8 |
| floor_large | 3 | 22.6 / 22.6 | 43.7 / 39.4 | 41.2 / 44.1 | 0 | 1 | 3 | 3 |
| terrain_large | 3 | 33.3 / 33.3 | 34.1 / 33.4 | 49.8 / 47.0 | 0 | 3 | 3 | 3 |
| ht_chantry | 1 | 16.9 / 16.9 | 36.7 / 27.7 | 25.7 / 25.7 | 1 | 0 | not run | 1 |
| ost002d | 1 | 26.4 / 26.4 | 37.7 / 37.1 | 31.5 / 31.5 | 1 | 0 | not run | 1 |

  Makespan reduction against VOR in %, this run / authors' files. Here MFC and MSTC* are means over the same instances as LS-MCPP,
  not over 144 as in the table above. VOR is identical in all 96. LS-MCPP: largest difference 2.9 points (floor_large), 46 of 96
  makespans identical, best or equal best planner in 90 of 96.
- **Separate script** on the saved paths and plans: 277 plans (CHA 87, MLA 94, ADA 96), 0 conflicts, every cell covered, makespans
  recomputed. Control: with every second robot delayed by 3 time units, 162 of the 277 plans have conflicts.
- **The published MSTC* baseline is obtained with the older code.** This replaces "likely cause, not proven" above. Commit cf0d3be made
  two changes: the path search counts turns, and the cost that balances the cuts counts turns. The commit before it, ed7d2f1, has
  the search of `navigate` (from github.com/reso1/MSTC_Star) in this repository. As released its MSTC* stops with a `KeyError`, because the cut
  cost includes the coarse root cell at both ends of the path. With these two ends left out (`path[1:-1]`) the makespans are identical to the
  authors' files in 864 of 864 instances (floor and terrain, small, medium and large). HEAD with both changes undone: identical in
  576 of 576 (small and medium). With only one of them undone, it is not.
- **Repeatability:** LS-MCPP gave the same makespans in six runs of 12 floor_small instances, also with different `PYTHONHASHSEED`.
  With AVX-512 switched off in NumPy, 2 of 36 floor_small makespans changed and the mean went from 31.7 to 31.5 %, the value of the first
  computer.
