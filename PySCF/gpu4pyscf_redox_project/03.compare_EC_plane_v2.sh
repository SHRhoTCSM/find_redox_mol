frame=009800
python /home/rhosh/find_redox_mol/PySCF/gpu4pyscf_redox_project/scripts/validations/ec_plane_angle_comparison.py  \
  results_stage1/xyz/SSIP_${frame}_0000.q_opt.xyz \
  results_stage5/reduction/xyz/SSIP_${frame}_0000.reduction_relaxed.xyz \
  --output-prefix validation/SSIP_${frame}_0000.ec_bending_v2


