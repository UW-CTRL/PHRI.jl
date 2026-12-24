# julia replay.jl <worker> <workers> <stride> <output.csv>
#
# For each condition, takes the start and goal states and the planner parameters
# stored with the authors' runs, simulates the 5 s episode again with the
# authors' own functions, and writes both sets of metrics, one row per run.
include(joinpath(@__DIR__, "phri_env.jl"))
include(joinpath(@__DIR__, "conditions.jl"))

const EPISODE = 50      # steps of 0.1 s
const HORIZON = 25      # planning horizon, 2.5 s
const HUMAN_START = [10., 0., pi, 0.]       # the same in every scenario

# evaluate_sim() sets time_horizon to the episode length in the parameters it
# saves (compute_path_efficiency), so the planning horizon is put back here.
function planner_hps(saved)
    hps = deepcopy(saved)
    hps.time_horizon = HORIZON
    hps
end

function rerun(c::Condition, saved::SimData)
    p = saved.sim_params
    robot, human = p.ego_planner_params, p.other_planner_params
    r0, h0 = saved.ego_states[1, :], copy(HUMAN_START)
    rg, hg = robot.opt_params.goal_state, human.opt_params.goal_state
    human_ip = InteractionPlanner(planner_hps(human.hps), planner_hps(human.counterpart_hps),
                                  h0, r0, hg, rg, "ECOS")
    if c.robot == "sfm"
        sfm = deserialize(joinpath(SETUP, "SFM_robot.dat"))
        redirect_stdout(devnull) do     # the function prints a type name per run
            simulate_human_social_forces(sfm, human_ip, r0, rg, EPISODE;
                                         ibr_iterations=c.human_iterations)
        end
    else
        robot_ip = InteractionPlanner(planner_hps(robot.hps), planner_hps(robot.counterpart_hps),
                                      r0, h0, rg, hg, "ECOS")
        simulate_oc(robot_ip, human_ip, EPISODE; ego_ibr_iterations=c.robot_iterations,
                    other_ibr_iterations=c.human_iterations)
    end
end

# ACC of Section V-C as a mean over the steps, which is the scale of Fig. 6
function acceleration(states, dt=0.1)
    v = states[:, 4] .* [cos.(states[:, 3]) sin.(states[:, 3])]
    mean(norm(v[i+1, :] - v[i, :]) / dt for i in 1:size(v, 1)-1)
end

function metrics(s::SimData)
    pi_index, goal = compute_path_irregularity_index(s), compute_distance_to_goal(s)
    [compute_minimum_distance(s)["Min Distance"], pi_index["ego PI"], pi_index["other PI"],
     goal["ego dist to goal"], goal["other dist to goal"],
     acceleration(s.ego_states), acceleration(s.other_states)]
end
const NAMES = ["min_dist", "pi_robot", "pi_human", "d2g_robot", "d2g_human",
               "acc_robot", "acc_human"]

function main(worker, workers, stride, output)
    open(output, "w") do io
        println(io, join(["condition"; "run"; "max_diff_robot"; "max_diff_human"; "step_ms";
                          "saved_" .* NAMES; "ours_" .* NAMES;
                          ["ours_rate_$i" for i in 1:49]], ","))
        for c in CONDITIONS
            c.robot == "hj" && continue      # needs a reachability table that is not in the repository
            data = deserialize(joinpath(RESULTS, c.file))
            jobs = collect(1:stride:length(data))
            for j in jobs[worker:workers:end]
                saved = data["Run $j"].sim_data
                out = rerun(c, saved)
                xr, ur, xh, uh = out[1:4]
                step_ms = length(out) > 4 ? 1000 * mean(out[5][1][2:end]) : NaN
                ours = SimData(saved.sim_params, ([0.], nothing), xr, ur, xh, uh)
                dist(a, b) = maximum(norm(a[t, 1:2] - b[t, 1:2]) for t in 1:size(a, 1))
                println(io, join([c.name; j; dist(xr, saved.ego_states); dist(xh, saved.other_states);
                                  step_ms; metrics(saved); metrics(ours);
                                  compute_dθ_dt(ours)["Ego dθ/dt"]], ","))
                flush(io)
            end
            println("worker $worker: $(c.name) done")
            flush(stdout)
        end
    end
end

main(parse.(Int, ARGS[1:3])..., ARGS[4])
