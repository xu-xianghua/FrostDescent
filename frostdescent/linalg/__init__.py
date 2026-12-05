"""
frostdescent.linalg
Linear solver layer:
  - pcg.py: Matrix-free Jacobi-PCG (GPU fused CUDA / GPU unfused / CPU matrix-free)
  - csr.py: Explicit CSR assembly and same-tolerance Jacobi-PCG (CPU SciPy / GPU cuSPARSE for V06 & A/B benchmarks)
"""

from .csr import assemble_csr_matrix, solve_csr_pcg
from .pcg import MatrixFreePCGSolver

__all__ = ["MatrixFreePCGSolver", "assemble_csr_matrix", "solve_csr_pcg"]
