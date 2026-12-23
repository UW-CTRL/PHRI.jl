# Installs the Julia packages that PHRI.jl needs, resolved against the General
# registry as it was on 2023-09-07 (the week the authors saved the results).
#
# Left out of the authors' Project.toml: Gurobi (commercial; the code only
# reaches it when solver == "Gurobi", the experiments use ECOS), IJulia, and
# packages that no file under src/ loads (Classes, ImplicitEquations, Ipopt,
# RedefStructs, Profile).
using Pkg
Pkg.activate(ENV["PHRI_ENV"])
# JuMP and Plots: the versions whose slugs appear in the authors' notebooks.
pinned = [PackageSpec(name="JuMP", version="1.11.0"),
          PackageSpec(name="Plots", version="1.38.17")]
others = ["AngleBetweenVectors", "Cairo", "ECOS", "EllipsisNotation",
          "ForwardDiff", "Gtk", "HiGHS", "Interpolations", "MAT", "Measures",
          "Parameters", "ProgressBars", "StaticArrays"]
Pkg.add([pinned; [PackageSpec(name=n) for n in others]])
Pkg.pin(["JuMP", "Plots"])
Pkg.precompile()
Pkg.status()

# The authors' notebooks print package paths; the 5-letter slug in such a path
# identifies the exact version. Compare ours with theirs.
for (name, slug) in [("Plots", "3BCH5"), ("JuMP", "AKvOr"),
                     ("MathOptInterface", "tWT4o"), ("RecipesBase", "BRe07")]
    dir = joinpath(first(DEPOT_PATH), "packages", name)
    println("slug ", name, ": authors ", slug, ", installed ", join(readdir(dir), " "))
end
