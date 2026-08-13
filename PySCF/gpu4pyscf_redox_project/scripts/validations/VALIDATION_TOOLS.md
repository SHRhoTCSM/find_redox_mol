# Redox workflow validation tools

## 1. Compare EC bending between reference Q and relaxed Q-1 structures

```bash
python scripts/compare_ec_bending.py \
  results_stage1/xyz/SSIP_009000_0000.q_opt.xyz \
  results_stage5/reduction/xyz/SSIP_009000_0000.reduction_relaxed.xyz \
  --output-prefix validation/SSIP_009000_0000.ec_bending
```

Outputs:

- `validation/SSIP_009000_0000.ec_bending.json`
- `validation/SSIP_009000_0000.ec_bending.csv`

The script detects intact EC molecules in the reference geometry and reuses
those atom indices in the relaxed geometry. It reports maximum carbonyl
improper torsion, carbonyl-C distance from the O3 plane, O-C-O angle sum,
C=O length, and local aligned RMSD.

## 2. Generate a spin-density cube during a new stage-5 calculation

Direct stage-5 execution:

```bash
python scripts/stage5_adiabatic_relaxation.py \
  results_stage2/json/SSIP_009000_0000.frontier_q.json \
  --output-dir results_stage5 \
  --mode reduction \
  --device gpu \
  --opt-level low \
  --write-spin-cube \
  --cube-resolution-bohr 0.25 \
  --cube-margin-bohr 5.0
```

Pipeline execution:

```bash
python scripts/run_redox_pipeline.py \
  --project-root . \
  --stages 5 \
  --device gpu \
  --write-stage5-spin-cube \
  --cube-resolution-bohr 0.25 \
  --cube-margin-bohr 5.0
```

Output:

```text
results_stage5/reduction/cube/
  SSIP_009000_0000.adiabatic_reduction_spin_density.cube
```

## 3. Generate the cube from an already-completed stage-5 result

This reruns only the final high-level single-point calculation. It does not
repeat geometry optimization.

```bash
python scripts/make_spin_density_cube.py \
  results_stage5/reduction/json/SSIP_009000_0000.adiabatic_reduction.json \
  --device gpu \
  --resolution-bohr 0.25 \
  --margin-bohr 5.0
```

The script checks that the recomputed energy agrees with the stored stage-5
energy within `1e-6 Ha` before writing the cube.

## 4. Validate output consistency

For the current reduction workflow:

```bash
python scripts/validate_redox_outputs.py \
  --project-root . \
  --tag SSIP_009000_0000 \
  --require-stages 1,2,3,5r \
  --output-prefix validation/SSIP_009000_0000.redox_validation
```

All clusters found in Stage 1:

```bash
python scripts/validate_redox_outputs.py \
  --project-root . \
  --all \
  --require-stages 1,2,3,5r
```

The checker verifies JSON success states, geometry hashes, method signatures,
SCF convergence, state charges, reference-energy reuse, EA/IP formulas,
`<S^2>`, final logged gradient diagnostics, spin-cube metadata, and EC bending.
