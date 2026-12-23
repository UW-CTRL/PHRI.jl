---
venue: ICRA
year: 2024
repo: UW-CTRL__PHRI.jl
url: https://github.com/UW-CTRL/PHRI.jl
commit: 3309c2c
paper: Legible and Proactive Robot Planning for Prosocial Human-Robot Interactions
languages: Julia
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (install_env.jl, phri_env.jl, conditions.jl, replay.jl, check.jl, run_demo.sh)
base_image: julia:1.9.3-bookworm
gpu_required: "no"
data: bundled (199 saved scenarios per condition in experimental_results/)
demo: simulates every 10th of the 199 head-on scenarios again for 4 robot policies x 2 human models and 3 markups, and compares the medians with the authors' saved runs and the peaks with Fig. 5a
run_command: docker build -t phri . && docker run --rm --init phri
result: success
result_detail: "8 of the 10 robot/human conditions of Figs. 5b and 6 simulated again (40 scenarios each): 55 of 56 medians within 10 % of the authors' saved runs; heading-rate peaks 0.258/0.199/0.136 rad/s for markup 1.1/1.0/0.9 (Fig. 5a: 0.245/0.197/0.137); Ours never closer than 0.973 m; HJ baseline not simulated again"
fixes: "Julia 1.9.3 and the package registry of 2023-09-07 (no Manifest in the repository; JuMP 1.11.0 and Plots 1.38.17 identified from the paths in the notebooks); Gurobi and IJulia left out (ECOS is the solver of the experiments); Xvfb because experiments.jl loads Gtk; planning horizon put back to 25 (the saved files hold 51); HJ baseline not simulated again, its reachability table is not in the repository"
image_size: 2.4 GB
build_minutes: 6
work_minutes: 130
date: "2026-12-23"
---

## Summary

The repository holds the planner of the paper (iterated best response with a markup on future cost and an inconvenience budget), the baselines, the authors' notebooks and their saved closed-loop runs. The paper has no tables: its results are the box plots and curves of Figs. 5 and 6. Those are drawn from 199 almost head-on scenarios per condition, all stored in `experimental_results/`.

The simulations were run again from the saved start states and planner parameters with the authors' code, for all conditions of the figures except the two with the HJ baseline. The medians, the effect of the markup and the conclusions of the paper come out again. Single runs do not repeat exactly on another machine: the median difference from the saved trajectory is 3 to 12 cm, depending on the condition, and some runs take a clearly different path (more than 1 m apart).

## Repository

- `src/planner.jl`, `planner_utils.jl`, `mpc.jl`, `dynamics.jl`: planner; `sim.jl`, `experiments.jl`: closed loop, sweeps, metrics; `human.jl`: social forces; `velocity_obstacles.jl`: HJ baseline.
- `src/data_analysis.ipynb` draws the figures; `src/experimental_setup.ipynb` lists the parameters.
- No open or closed issues. The other branches are automatic CompatHelper branches (one line of `Project.toml` each). The README takes its two pictures from the branch `ibr_dev` of another repository, `ProactiveHRI.jl`, which gives 404 without an account of the authors (private, renamed or deleted: not known). Both files are also in this repository (`animations/avoidance.gif`, `figs/markup1dot1-headon.png`).

## Steps

1. **Which file is which figure.** The saved data were summarised first, without simulating. There are two sets for the IBR human. The one named `*_cooperative_human_head_on.dat` is the one drawn in the paper: the SFM robot ends 4.07 m from its goal (Fig. 6: about 4.1; the other set gives 5.63), the largest PI of a human facing OC is 33.5 rad and its largest final distance 6.04 m (both visible as outliers in Fig. 6), the smallest distance of OC is 0.805 m (outlier in Fig. 5b). vIBR is `ibr_robot_*`.
2. **Pass criterion**, written at 14:06 before the first simulation and not changed, for 20 of the 199 scenarios (every 10th):
   - (a) 8 conditions x 7 metrics (minimum distance; PI, distance to goal and acceleration of robot and human): the median is within 10 % of the authors' saved runs for the same scenarios in at least 50 of the 56 cases;
   - (b) the first peak of the mean heading rate is within 10 % of Fig. 5a (read from the page image: 0.245, 0.197 and 0.137 rad/s for a markup of 1.1, 1.0, 0.9) and grows with the markup;
   - (c) the paper's conclusions hold: the human turns more than 1.5 times as much with SFM as with Ours, for both human models; the robot of Ours accelerates less than OC and vIBR; no run of Ours comes closer than 0.95 m.
3. **Environment.** The repository has no Manifest (it is in `.gitignore`, the usual convention for a Julia package). The notebooks give Julia 1.9.3, and the `.dat` files have serialization version 20, that of Julia 1.9. Package paths printed in the notebooks contain the version slug (`Plots/3BCH5`, `JuMP/AKvOr`, `MathOptInterface/tWT4o`, `RecipesBase/BRe07`). With the General registry of 2023-09-07, and JuMP 1.11.0 and Plots 1.38.17 pinned, all four slugs are the authors'.
4. **Gurobi** is in `Project.toml`, but the experiments use ECOS and no `.jl` file loads it (`data_analysis.ipynb` has a `using Gurobi`, and some examples in `demo.ipynb` select it). It was left out; no licence was involved.
5. **Display.** `experiments.jl` loads Gtk, which stops with `InitError: Cannot open display`. The demo starts Xvfb.
6. **Planning horizon.** `compute_path_efficiency` sets `hps.time_horizon` to the episode length in the object that is then saved, so the files hold 51. `replay.jl` puts back 25 (2.5 s, as in the paper and `experimental_setup.ipynb`). The saved parameters of the other agent, which that function does not touch, still hold 25 in the files of OC, vIBR and Ours. The change also reaches the planner objects of the caller. Tested with scenario 41: a second `run_experiment` with the same objects stops with a `DimensionMismatch` for Ours, and for SFM it runs without a message but the human plans with a horizon of 51 (human PI 93.1 instead of 13.8 rad). With `deepcopy` of the two `hps` in that function, the second call equals the first in both cases. Objects loaded again before each experiment are not affected, and the saved runs agree with a horizon of 25.
7. **IBR iterations** are not saved. They follow Section V-A: OC 1, the rest 3. The SFM robot is `experimental_setup/SFM_robot.dat`.
8. **ACC.** The paper's formula is a sum divided by the time step; the values of Fig. 6 (0.2 to 1.5) are those of the mean over the 50 steps, which is what `replay.jl` computes. With the formula and a time step of 0.1 s, the saved runs of Ours give a median of 26.2 instead of 0.52. It is a constant factor of 50 (the formula is right if Δt is read as the 5 s of the episode), so the comparison between methods does not change. The code that drew this panel is not in the repository. `compute_average_acceleration_per_segment` in the repository is another quantity (the absolute value of the mean change of speed).
9. **First run** (20 scenarios, 21 min): all simulations finished, then `check.jl` stopped with a `BoundsError` because of an error of mine in the file-name filter. It was corrected and run on the same output: PASS. **Second run**, final image, 40 scenarios (every 5th): 42 min, PASS. All 220 runs that both have in common are identical in every digit, so on one machine the simulation is deterministic (the noise is seeded).
10. **README example**: works with `using ProactiveHRI` in place of `using PHRI` (the name of the module and of the package in `Project.toml`; installed as the README says, `using PHRI` gives `Package PHRI not found`); the smallest planned distance is 1.006 m for a collision radius of 1 m.

Containers ran with `--cpus=2`, one at a time, two worker processes; no GPU.

## Result

Second run, final image, `PHRI_STRIDE=5` (`*` marks a median outside 10 %):

```
Median over the simulated scenarios: again / authors' saved runs, same scenarios
robot/hum    n      min_dist      pi_robot      pi_human     d2g_robot     d2g_human     acc_robot     acc_human | runs within 1 cm
SFM/IBR     40  1.004/1.006   1.218/1.198  12.884/12.945   4.062/4.060   3.510/3.512   0.379/0.380   0.698/0.667 | 3
OC/IBR      40  0.998/0.998   5.442/5.435   6.119/5.994   3.322/3.318   3.369/3.366   0.723/0.721   0.571/0.576 | 3
vIBR/IBR    40  0.998/0.998   4.954/5.146   5.950/5.940   3.314/3.320   3.360/3.364   0.651/0.678   0.550/0.571 | 4
Ours/IBR    40  0.995/0.995   4.973/4.930   5.350/5.340   3.363/3.367   3.346/3.346   0.518/0.524   0.546/0.546 | 3
SFM/OC      40  0.997/0.997   1.115/1.258* 15.077/14.693   4.103/4.101   3.650/3.624   0.383/0.383   0.964/0.971 | 6
OC/OC       40  1.000/1.000   6.091/5.934   6.293/6.457   3.352/3.361   3.360/3.364   0.756/0.786   0.714/0.724 | 6
vIBR/OC     40  1.000/1.000   6.035/5.820   6.286/6.067   3.341/3.342   3.341/3.348   0.755/0.752   0.734/0.710 | 2
Ours/OC     40  0.998/0.998   5.376/5.540   6.873/6.372   3.374/3.381   3.409/3.388   0.555/0.565   0.746/0.696 | 0
(a) medians within 10 %: 55 of 56 (needed 50)
    mu=1.1: first peak of the mean heading rate 0.258 rad/s (Fig. 5a: 0.245)
    mu=1.0: first peak of the mean heading rate 0.199 rad/s (Fig. 5a: 0.197)
    mu=0.9: first peak of the mean heading rate 0.136 rad/s (Fig. 5a: 0.137)
(b) peaks within 10 % and growing with the markup: true
(c) human turns > 1.5x more with SFM than with Ours: true; Ours has the lowest robot acceleration of the three planners: true
    smallest distance in any run of Ours 0.973 m (needed 0.95)
[demo] RESULT: PASS
```

First run, 20 scenarios: 56 of 56 medians, peaks 0.256 / 0.192 / 0.138 rad/s, smallest distance of Ours 0.992 m, PASS.

Against the paper (medians read from the box plots of Fig. 6, so only to about the thickness of a line):

| | paper | again (40 scenarios) |
| --- | --- | --- |
| Human PI, SFM / Ours, IBR human (rad) | about 13 / 5.5 | 12.9 / 5.35 |
| Human PI, SFM / Ours, OC human (rad) | about 15 / 6 | 15.1 / 6.9 |
| Robot ACC, OC / vIBR / Ours, IBR human (m/s²) | about 0.72 / 0.67 / 0.52 | 0.72 / 0.65 / 0.52 |
| Robot ACC, OC / vIBR / Ours, OC human (m/s²) | about 0.77 / 0.76 / 0.55 | 0.76 / 0.76 / 0.56 |
| Peak heading rate, markup 1.1 / 1.0 / 0.9 (rad/s) | 0.245 / 0.197 / 0.137 | 0.258 / 0.199 / 0.136 |

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/UW-CTRL__PHRI.jl.git
cd UW-CTRL__PHRI.jl
docker build -t phri .
docker run --rm --init phri                       # about 20 min
docker run --rm --init -e PHRI_STRIDE=5 phri      # about 40 min
```

`PHRI_STRIDE=1` simulates all 199 scenarios. To keep the per-run CSV files, mount a folder that is writable for the container's user at `/out`.

## Limitations / notes

- **HJ not simulated again.** It reads `../hj_cache/DynamicallyExtendedUnicycle_VO_50_50_10_20_20.mat`, which is not in the repository. No substitute table was computed. The authors' saved HJ runs agree with Fig. 6 (robot PI: median 10.4, largest 29.0 rad; distance to goal 7.29 m).
- **40 of 199 scenarios**, spread evenly over the approach angles, not all of them. Outliers therefore differ from the figures.
- The distance to goal is nearly the same for OC, vIBR and Ours (3.3 to 3.4 m), and a 10 % tolerance does not separate these three planners in that metric or in the minimum distance. The parts of the check that can tell methods apart are PI, ACC, (b) and (c).
- **Trajectories.** Largest distance between a repeated and a saved trajectory: median per condition 3 to 12 cm, largest 4 m. The start is almost symmetric, so small numerical differences may well decide the passing side (not checked run by run). The cause of the first difference (processor, linear algebra library) was not investigated.
- **Acceleration weight.** In the saved parameters the robot of Ours has a weight of 1 on its acceleration, OC and vIBR 0.3; the paper does not mention this. It does not explain the result: with a weight of 1 for all three (20 scenarios, every 10th), the median robot ACC is 0.53 (Ours), 0.64 (vIBR) and 0.69 m/s² (OC) with the IBR human, and 0.55, 0.74 and 0.77 with the OC human.
- **Outliers with the markup set.** With markup 1.0, scenario 51 brings the agents to 0.07 m of each other in our run (0.97 m in the saved run). The saved set also has close passes with these parameters (smallest 0.51 m). They are not the parameters of "Ours": the control weights are 20 instead of 1.
- **Collision radius.** The paper says that Ours "does not violate the collision radius threshold". In the saved data the minimum distance of Ours is 0.972 m at the lowest and 0.995 m in the median, just below 1 m, as expected from a soft constraint; ours: 0.973 and 0.995 m.
- **Spread.** With the OC human, the PI of the human facing Ours varies more than with vIBR (interquartile range 3.5 against 1.0 rad; saved runs 2.9 against 0.9), visible in Fig. 6 too. The paper words its claim as lower variance "or" more equitable "or" better for the robot.
- **Time per planning step** (two workers on a shared host, so only indicative): 126 to 140 ms for Ours, 84 to 95 ms for vIBR. The saved runs give 95 to 101 and 65 to 66 ms; the paper quotes about 67 ms.
- Not repeated: the wall and multi-agent example (Fig. 3), the human-in-the-loop experiment (Fig. 4, needs ROS and a person) and the heading curves of Fig. 5a, right.

## Reviewer note (2026-12-23)

- The medians were computed again from the CSV files of the second run with a separate script: 55 of 56 are within 10 %, and 21 of 21 for the three markup sets. The peaks of the heading rate are the same as above. The 220 runs that both executions share are identical in all columns except the time per step.
- Fig. 5a and 5b were compared with the page image: the three peaks and the outliers below the collision radius for SFM and OC agree.
- The criterion file is dated 14:06, before the first simulation.
- **Why success with one baseline missing:** the planner of the paper and three of its four baselines were simulated again with the authors' code, start states and parameters, and the results agree with the figures. Only the HJ baseline, whose table is not in the repository, comes from the saved runs. 40 of 199 scenarios were used.
