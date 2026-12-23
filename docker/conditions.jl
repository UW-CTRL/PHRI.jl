# The conditions of Figs. 5 and 6 of the paper and the file with the authors'
# saved runs. There are two sets for the IBR human; the "cooperative_human" one is
# the set drawn in the paper (Fig. 6: SFM robot ends 4.1 m from its goal, against
# 5.6 m in SFM_robot_ibr_human.dat; largest PI of a human facing OC 33.5 rad).
# Robot and human IBR iterations are not stored in the files; they follow
# Section V-A (OC: no IBR, i.e. 1; vIBR and Ours: 3; IBR human: 3).
struct Condition
    name::String
    robot::String        # planner | sfm | hj
    file::String
    robot_iterations::Int
    human_iterations::Int
end

const CONDITIONS = [
    Condition("SFM/IBR",  "sfm",     "SFM_robot_cooperative_human_head_on.dat", 0, 3),
    Condition("HJ/IBR",   "hj",      "HJ_robot_cooperative_human_head_on.dat", 0, 3),
    Condition("OC/IBR",   "planner", "OC_robot_cooperative_human_head_on.dat", 1, 3),
    Condition("vIBR/IBR", "planner", "ibr_robot_cooperative_human_head_on.dat", 3, 3),
    Condition("Ours/IBR", "planner", "ProactiveHRI_robot_cooperative_human_head_on.dat", 3, 3),
    Condition("SFM/OC",   "sfm",     "SFM_robot_oc_human_head_on.dat", 0, 1),
    Condition("HJ/OC",    "hj",      "HJ_robot_oc_human_head_on.dat", 0, 1),
    Condition("OC/OC",    "planner", "oc_robot_oc_human_head_on.dat", 1, 1),
    Condition("vIBR/OC",  "planner", "ibr_robot_oc_human_head_on.dat", 3, 1),
    Condition("Ours/OC",  "planner", "ProactiveHRI_robot_oc_human_head_on.dat", 3, 1),
    Condition("mu=1.1",   "planner", "ProactiveHRI_high_markup_head_on.dat", 3, 3),
    Condition("mu=1.0",   "planner", "ProactiveHRI_no_markup_head_on.dat", 3, 3),
    Condition("mu=0.9",   "planner", "ProactiveHRI_low_markup_head_on.dat", 3, 3),
]
