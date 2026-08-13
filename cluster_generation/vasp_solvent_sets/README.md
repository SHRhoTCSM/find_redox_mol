# VASP LiPF6 / carbonate-solvent input sets

## What is included

- 3 Li atoms and 3 PF6 groups in every cell
- EC, DMC, EMC and DEC compositions listed in `compositions.csv`
- Total atom counts close to the uploaded 384-atom reference
- The uploaded cell dimensions: 21.202355 x 21.204654 x 21.214228 angstrom
- Gamma-only `KPOINTS`
- A short fixed-cell pre-relaxation input and a 300 K NVT AIMD input
- `molecule_map.json`, preserving the molecule identity of every POSCAR atom

No atom is fixed. Every POSCAR coordinate has `T T T`.

## Important limitation

The generated POSCARs are random packed starting structures. They are not equilibrated
solvation structures. Run at least the pre-relaxation and thermal equilibration before using
frames for Li coordination, CIP/SSIP statistics, or DFT cluster extraction. For reliable liquid
ensembles, classical force-field equilibration followed by VASP AIMD is preferable to starting
production AIMD directly from these files.

The reference box corresponds to a low mass density for these molecule counts. It is retained
only to make a controlled comparison with the uploaded setup. For physical electrolyte density,
rebuild the box size from the target composition, concentration and measured density.

## Usage

Generate all example sets:

```bash
python make_vasp_solvent_sets.py
```

Generate a custom list by editing `compositions.csv`, then rerun the script.

For each directory:

1. Copy `INCAR.pre_relax` to `INCAR` and run a short relaxation.
2. Copy `CONTCAR` to `POSCAR`.
3. Replace `INCAR` with the supplied AIMD `INCAR`.
4. Create the licensed POTCAR in `C F H Li O P` order.
5. Run VASP.

## Why the fixed C atom was removed

The uploaded POSCAR fixes only the first C atom (`F F F`) while every other atom is mobile.
The INCAR contains no setting that requires this. The fixed atom is the carbonyl carbon of one
EC molecule and acts as an artificial anchor. It may have been introduced to suppress whole-cell
translation or left over from structure preparation, but the file itself cannot prove the intent.
For periodic liquid AIMD, fixing one solvent atom biases that molecule and its local environment,
so these generated inputs leave all atoms mobile.
