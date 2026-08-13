import torch
import ase
import sevenn

print("SevenNet :", sevenn.__version__)
print("ASE      :", ase.__version__)
print("PyTorch  :", torch.__version__)
print("CUDA     :", torch.cuda.is_available())
from sevenn.nn.cue_helper import is_cue_available
print("cuEquivariance available:", is_cue_available())
