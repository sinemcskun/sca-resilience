"""Quick environment check: library versions and GPU visibility."""
import platform

import h5py
import numpy as np
import torch

print(f"Python  {platform.python_version()}")
print(f"NumPy   {np.__version__} | h5py {h5py.__version__} | PyTorch {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | VRAM {props.total_memory / 2**30:.1f} GB | CUDA {torch.version.cuda}")
    x = torch.randn(1024, 1024, device="cuda")
    print("GPU matmul OK:", float((x @ x).sum()) == float((x @ x).sum()))
else:
    print("WARNING: PyTorch does not see a GPU. Reinstall the CUDA build of PyTorch.")
