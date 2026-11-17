import sys

import matplotlib
import numpy as np
import scipy
import torch


def main():
    print("Python interpreter:", sys.executable)
    print("Python version:", sys.version.split()[0])
    print("PyTorch version:", torch.__version__)
    print("NumPy version:", np.__version__)
    print("SciPy version:", scipy.__version__)
    print("Matplotlib version:", matplotlib.__version__)

    # CPU is sufficient for our initial experiments.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    x = torch.tensor([1.0, 2.0, 3.0], device=device)

    print("Device:", device)
    print("Tensor calculation:", x * 2)
    print("Environment check passed!")


if __name__ == "__main__":
    main()