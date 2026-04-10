"""Build-time GPU backend selection (domain layer).

CuPy picks exactly one native stack at compile time: NVIDIA CUDA, AMD ROCm (HIP),
Moore Threads MUSA, or stub headers. This module encodes those rules so tests and
``Context`` stay aligned (DDD-style bounded context for installer configuration).
"""
from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cupy_builder._context import Context


class GpuBackendKind(Enum):
    STUB = 'stub'
    HIP = 'hip'
    MUSA = 'musa'
    CUDA = 'cuda'


def validate_gpu_backend_env(
    *,
    use_stub: bool,
    use_hip: bool,
    use_musa: bool,
) -> None:
    flags = (use_stub, use_hip, use_musa)
    if sum(1 for f in flags if f) > 1:
        raise ValueError(
            'At most one of CUPY_INSTALL_USE_STUB, CUPY_INSTALL_USE_HIP, '
            'and CUPY_INSTALL_USE_MUSA may be set to a truthy value.')


def active_gpu_backend(ctx: Context) -> GpuBackendKind:
    if ctx.use_stub:
        return GpuBackendKind.STUB
    if ctx.use_hip:
        return GpuBackendKind.HIP
    if ctx.use_musa:
        return GpuBackendKind.MUSA
    return GpuBackendKind.CUDA
