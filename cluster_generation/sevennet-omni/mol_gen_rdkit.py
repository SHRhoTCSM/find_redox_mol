from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem

SMILES = {
    "EC":  "O=C1OCCO1",
    "EMC": "CCOC(=O)OC",
    "DMC": "COC(=O)OC",
    "DEC": "CCOC(=O)OCC",
}

outdir = Path("molecules")
outdir.mkdir(exist_ok=True)

for name, smiles in SMILES.items():
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))

    result = AllChem.EmbedMolecule(
        mol,
        AllChem.ETKDGv3(),
    )
    if result != 0:
        raise RuntimeError(f"{name}: 3D 구조 생성 실패")

    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol)
    else:
        AllChem.UFFOptimizeMolecule(mol)

    Chem.MolToXYZFile(mol, str(outdir / f"{name}.xyz"))
