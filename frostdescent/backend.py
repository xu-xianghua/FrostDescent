"""
frostdescent.backend
Unified array backend abstraction (NumPy CPU / CuPy GPU) ensuring identical
discrete operators and physical closures across CPU reference and GPU production runs.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False


@dataclass(frozen=True)
class ArrayBackend:
    """Encapsulate NumPy (CPU) or CuPy (GPU) backend operations, sync, and memory queries."""

    name: str  # "cpu" or "gpu"
    xp: Any

    @property
    def is_gpu(self) -> bool:
        return self.name == "gpu"

    def asarray(self, arr: Any, dtype=np.float64):
        return self.xp.asarray(arr, dtype=dtype)

    def to_numpy(self, arr: Any) -> np.ndarray:
        if self.is_gpu:
            return cp.asnumpy(arr)
        return np.asarray(arr)

    def synchronize(self) -> None:
        if self.is_gpu:
            cp.cuda.Stream.null.synchronize()

    def free_memory_pool(self) -> None:
        if self.is_gpu:
            cp.get_default_memory_pool().free_all_blocks()

    def memory_info_bytes(self) -> Dict[str, int]:
        """Return memory usage in bytes (distinguishing active used bytes vs. pool reserved bytes)."""
        if not self.is_gpu:
            return {"used_bytes": 0, "reserved_bytes": 0}
        pool = cp.get_default_memory_pool()
        return {
            "used_bytes": int(pool.used_bytes()),
            "reserved_bytes": int(pool.total_bytes()),
        }

    def device_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "backend": self.name,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        }
        if self.is_gpu:
            dev = cp.cuda.Device()
            props = cp.cuda.runtime.getDeviceProperties(dev.id)
            info["cupy"] = cp.__version__
            info["cuda_runtime"] = int(cp.cuda.runtime.runtimeGetVersion())
            info["gpu_name"] = props["name"].decode("utf-8", errors="ignore")
            info["gpu_total_vram_bytes"] = int(props["totalGlobalMem"])
        return info


def get_backend(device: str = "gpu") -> ArrayBackend:
    """Return a 'gpu' or 'cpu' backend instance; 'auto' prefers GPU and falls back to CPU if CuPy is unavailable."""
    key = str(device).lower().strip()
    if key == "auto":
        key = "gpu" if CUPY_AVAILABLE else "cpu"
    if key in ("gpu", "cuda", "cupy"):
        if not CUPY_AVAILABLE:
            raise ImportError("CuPy is not installed; install cupy-cuda12x or select backend='cpu'.")
        return ArrayBackend(name="gpu", xp=cp)
    if key in ("cpu", "numpy"):
        return ArrayBackend(name="cpu", xp=np)
    raise ValueError(f"Unsupported backend '{device}'. Expected 'gpu', 'cpu', or 'auto'.")
