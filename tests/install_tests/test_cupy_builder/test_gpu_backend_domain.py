from __future__ import annotations

import pytest

from cupy_builder.domain.gpu_backend import (
    GpuBackendKind,
    active_gpu_backend,
    validate_gpu_backend_env,
)
from cupy_builder._context import Context


class TestValidateGpuBackendEnv:
    def test_ok_single(self) -> None:
        validate_gpu_backend_env(use_stub=False, use_hip=False, use_musa=False)
        validate_gpu_backend_env(use_stub=True, use_hip=False, use_musa=False)
        validate_gpu_backend_env(use_stub=False, use_hip=True, use_musa=False)
        validate_gpu_backend_env(use_stub=False, use_hip=False, use_musa=True)

    def test_rejects_combinations(self) -> None:
        with pytest.raises(ValueError):
            validate_gpu_backend_env(
                use_stub=True, use_hip=True, use_musa=False)
        with pytest.raises(ValueError):
            validate_gpu_backend_env(
                use_stub=False, use_hip=True, use_musa=True)
        with pytest.raises(ValueError):
            validate_gpu_backend_env(
                use_stub=True, use_hip=False, use_musa=True)


class TestActiveGpuBackend:
    def test_active(self) -> None:
        root = '/tmp'
        assert active_gpu_backend(
            Context(root, _env={}, _argv=[])) is GpuBackendKind.CUDA
        assert active_gpu_backend(
            Context(root, _env={'CUPY_INSTALL_USE_STUB': '1'}, _argv=[])
        ) is GpuBackendKind.STUB
        assert active_gpu_backend(
            Context(root, _env={'CUPY_INSTALL_USE_HIP': '1'}, _argv=[])
        ) is GpuBackendKind.HIP
        assert active_gpu_backend(
            Context(root, _env={'CUPY_INSTALL_USE_MUSA': '1'}, _argv=[])
        ) is GpuBackendKind.MUSA
