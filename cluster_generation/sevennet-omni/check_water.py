import torch
from ase.build import molecule
from sevenn.calculator import SevenNetCalculator
from sevenn.nn.cue_helper import is_cue_available

print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))
print("cuEquivariance installed:", is_cue_available())

atoms = molecule("H2O")
atoms.center(vacuum=5.0)

atoms.calc = SevenNetCalculator(
    model="7net-omni",
    modal="mpa",
    device="cuda",
    enable_cueq=False,
    enable_oeq=True,
)

print("Energy [eV]:", atoms.get_potential_energy())
print("Max force [eV/A]:", abs(atoms.get_forces()).max())
