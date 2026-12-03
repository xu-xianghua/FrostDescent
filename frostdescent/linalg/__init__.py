"""
frostdescent.linalg
线性求解器层：
  - pcg.py: 无矩阵 Jacobi-PCG（支持 GPU 融合 CUDA 核 / GPU 未融合 / CPU 无矩阵）
  - csr.py: 显式 CSR 组装与同容差 Jacobi-PCG（CPU SciPy / GPU cuSPARSE，用于 V06 验证与 A/B 性能对照）
"""

from .csr import assemble_csr_matrix, solve_csr_pcg
from .pcg import MatrixFreePCGSolver

__all__ = ["MatrixFreePCGSolver", "assemble_csr_matrix", "solve_csr_pcg"]
