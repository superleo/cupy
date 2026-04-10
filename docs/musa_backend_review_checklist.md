# MUSA backend — code review checklist

Use this list when reviewing changes under `cupy_backends/musa/`, MUSA-related
facades, and installer code (`install/cupy_builder/`).

## Build / configuration

- [ ] At most one of `CUPY_INSTALL_USE_STUB`, `CUPY_INSTALL_USE_HIP`, and
      `CUPY_INSTALL_USE_MUSA` is active; `Context` raises on conflicts.
- [ ] `CUPY_USE_MUSA` is defined only for non-stub MUSA builds, alongside
      existing `CUPY_USE_HIP` / `CUPY_NO_CUDA` rules.
- [ ] `get_compiler_setting(ctx)` resolves include/lib paths from `MUSA_HOME`
      (default `/usr/local/musa` when present) and honors `MCC` for the device
      compiler.
- [ ] Feature probes in `_features.py` list headers and libraries that exist on
      a reference MUSA SDK install; versions are checked via
      `check_musa_version` / `get_musa_version`.
- [ ] Cython `compile_time_env` exposes `CUPY_MUSA_VERSION` on MUSA builds.

## C / C++ shims (CUDA-shaped API → MUSA / MU)

- [ ] `cupy_backend_runtime.h` / `cupy_backend.h` route to
      `musa/cupy_musa_runtime.h` and `musa/cupy_musa_driver.h` when
      `CUPY_USE_MUSA` is set.
- [ ] Library facades (`cupy_blas.h`, `cupy_sparse.h`, `cupy_rand.h`,
      `cupy_nccl.h`, `cupy_lapack.h`, `cupy_profiler.h`, `cupy_tx.h`,
      `cupy_complex.h`, `cupy_cutensor.h`, `cupy_cusparselt.h`) include MUSA
      branches or explicitly share HIP/stub behavior where appropriate.
- [ ] Runtime exposes `musa_environment` in every backend (CUDA, HIP, stub,
      MUSA) so Cython can bind `is_musa` / `_is_musa_environment`.
- [ ] Driver shims map `cu*` entry points to `mu*` APIs where the vendor
      documents them; return types use `CUresult` consistently.
- [ ] Generated or derived headers (e.g. from HIP templates) were reconciled
      with actual Moore Threads header names (`mublas_v2.h`, `musolver_dn.h`,
      `mccl.h`, `mufft.h`, etc.).

## Python / Cython runtime

- [ ] `cupy_backends.cuda.api.runtime` defines `is_musa` and
      `_is_musa_environment` without breaking CUDA Python or HIP builds.
- [ ] Device `.cu` compilation uses `mcc` on Unix when `ctx.use_musa` is true;
      Windows fails fast with a clear message.

## Tests (TDD)

- [ ] `tests/install_tests/test_cupy_builder/test_gpu_backend_domain.py` passes:
      validation rules and `active_gpu_backend` mapping.
- [ ] `tests/install_tests/test_cupy_builder/test_context.py` covers
      `CUPY_INSTALL_USE_MUSA` and backend conflict errors.

## Docs / ops

- [ ] Installation docs mention `CUPY_INSTALL_USE_MUSA`, `MUSA_HOME`, and `MCC`.
- [ ] CI or a manual build log exists for at least one supported MUSA toolkit
      version.
