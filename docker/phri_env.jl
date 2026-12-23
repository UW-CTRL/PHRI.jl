# Loads the authors' sources into Main, in the order of their notebooks
# (src/data_analysis.ipynb, first cell). The saved .dat files need this: their
# types were serialized as Main.SimMetrics etc., not as ProactiveHRI.SimMetrics.
using Pkg
Pkg.activate(ENV["PHRI_ENV"]; io=devnull)
using Serialization, Statistics

const SRC = normpath(joinpath(@__DIR__, "..", "src"))
const RESULTS = normpath(joinpath(@__DIR__, "..", "experimental_results"))
const SETUP = normpath(joinpath(@__DIR__, "..", "experimental_setup"))

for f in ("dynamics.jl", "planner.jl", "planner_utils.jl", "utils.jl", "plotting.jl",
          "mpc.jl", "sim.jl", "experiments.jl", "velocity_obstacles.jl")
    include(joinpath(SRC, f))
end
