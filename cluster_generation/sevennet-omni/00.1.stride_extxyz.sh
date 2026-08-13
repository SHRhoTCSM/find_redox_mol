sys_label="pure_EC" #"mix_DMC_EMC_1to1" #"mix_EC_EMC_1to1" #
process="npt_nose_hoover"
temp=423
python traj_to_extxyz.py results/run_${sys_label}/prod/${temp}K/${process}.traj --stride 10 -o ./traj_data/${sys_label}_${temp}K_${process}.extxyz
