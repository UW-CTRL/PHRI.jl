# julia check.jl <folder with replay_*.csv>
# Compares the repeated simulations with the authors' saved runs and the paper.
using DelimitedFiles, Printf, Statistics

const METRICS = ["min_dist", "pi_robot", "pi_human", "d2g_robot", "d2g_human", "acc_robot", "acc_human"]
const COMPARED = ["SFM/IBR", "OC/IBR", "vIBR/IBR", "Ours/IBR", "SFM/OC", "OC/OC", "vIBR/OC", "Ours/OC"]
# Fig. 5a, left: height of the first peak of the mean heading rate (rad/s)
const PEAKS = [("mu=1.1", 0.245), ("mu=1.0", 0.197), ("mu=0.9", 0.137)]
const TOLERANCE = 0.10
const NEEDED = 50       # of the 56 medians

function main(folder)
    files = filter(f -> startswith(basename(f), "replay_") && endswith(f, ".csv"), readdir(folder; join=true))
    tables = [readdlm(f, ',') for f in files]
    head = String.(tables[1][1, :])
    rows = vcat([t[2:end, :] for t in tables]...)
    col(name) = findfirst(==(name), head)
    pick(c, name) = Float64.(rows[rows[:, 1] .== c, col(name)])

    println("Median over the simulated scenarios: again / authors' saved runs, same scenarios")
    @printf("%-9s %4s %13s %13s %13s %13s %13s %13s %13s | %s\n", "robot/hum", "n", METRICS..., "runs within 1 cm")
    within = 0
    for c in COMPARED
        @printf("%-9s %4d", c, length(pick(c, "run")))
        for m in METRICS
            ours, saved = median(pick(c, "ours_" * m)), median(pick(c, "saved_" * m))
            ok = abs(ours - saved) <= TOLERANCE * saved
            within += ok
            @printf(" %6.3f/%5.3f%s", ours, saved, ok ? " " : "*")
        end
        same = max.(pick(c, "max_diff_robot"), pick(c, "max_diff_human")) .< 0.01
        @printf("| %d\n", count(same))
    end
    @printf("(a) medians within %d %%: %d of %d (needed %d)\n", 100TOLERANCE, within, length(COMPARED) * length(METRICS), NEEDED)
    a = within >= NEEDED

    peaks = Float64[]
    for (c, paper) in PEAKS
        curve = [mean(pick(c, "ours_rate_$i")) for i in 2:23]
        push!(peaks, maximum(curve))
        @printf("    %s: first peak of the mean heading rate %.3f rad/s (Fig. 5a: %.3f)\n", c, peaks[end], paper)
    end
    b = all(abs.(peaks .- last.(PEAKS)) .<= TOLERANCE .* last.(PEAKS)) && issorted(peaks; rev=true)
    println("(b) peaks within 10 % and growing with the markup: ", b)

    med(c, m) = median(pick(c, "ours_" * m))
    c1 = all(med("SFM/$h", "pi_human") > 1.5 * med("Ours/$h", "pi_human") for h in ("IBR", "OC"))
    c2 = all(med("Ours/$h", "acc_robot") < min(med("OC/$h", "acc_robot"), med("vIBR/$h", "acc_robot")) for h in ("IBR", "OC"))
    lowest = minimum([pick("Ours/IBR", "ours_min_dist"); pick("Ours/OC", "ours_min_dist")])
    println("(c) human turns > 1.5x more with SFM than with Ours: ", c1, "; Ours has the lowest robot acceleration of the three planners: ", c2)
    @printf("    smallest distance in any run of Ours %.3f m (needed 0.95)\n", lowest)
    pass = a && b && c1 && c2 && lowest >= 0.95
    println("[demo] RESULT: ", pass ? "PASS" : "FAIL")
    pass
end

exit(main(ARGS[1]) ? 0 : 1)
