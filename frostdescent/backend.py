"""
frostdescent.backend
统一数组后端抽象（NumPy CPU / CuPy GPU），使同一份离散算子与物理闭合代码
可在 CPU 参考端与 GPU 生产端以完全一致的数学公式运行。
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
    """封装 NumPy (CPU) 或 CuPy (GPU) 后端操作与显存/同步查询。"""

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
        """返回内存/显存占用字节数（区分已使用与内存池保留）。"""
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
    """获取 'gpu' 或 'cpu' 后端实例；'auto' 优先 GPU 并在无 CuPy 时退回 CPU。"""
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
