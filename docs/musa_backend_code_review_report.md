# MUSA backend — code review report

**Scope reviewed:** New Moore Threads MUSA compile-time backend (CUDA-shaped
includes and symbols, runtime `musa*` / driver `mu*` mapping), installer
integration, domain rules for mutually exclusive backends, and unit tests for
configuration.  
**Reviewer:** automated implementation pass (Cursor agent).  
**Date:** 2026-04-10.

## Summary

CuPy’s multi-backend model remains **compile-time selection**: HIP (ROCm), MUSA,
or NVIDIA CUDA, with optional stub builds. MUSA follows the same pattern as HIP:
Python and Cython keep `cupy_backends.cuda.*` and `cuda*`/`cu*` names at the API
boundary; vendor code is reached through headers under `cupy_backends/musa/`.

A small **domain** module (`install/cupy_builder/domain/gpu_backend.py`)
centralizes backend exclusivity and classification for tests and documentation.

## Findings

### Strengths

- Clear separation between **facade headers** (`cupy_backends/cupy_*.h`) and
  **vendor shims** (`cupy_backends/musa/*`), mirroring the HIP layout.
- `Context` now validates conflicting `CUPY_INSTALL_*` flags early.
- `runtime` exposes `musa_environment`, `is_musa`, and `_is_musa_environment`
  parallel to HIP.
- TDD hooks: domain tests plus context tests for MUSA env and conflicts.

### Risks / follow-ups (medium–high)

1. **Header and symbol names** in `cupy_backends/musa/*.h` were largely derived
   from HIP shims via scripted substitution. They **must be validated** against a
   real MUSA SDK (types such as `musaCtx_t`, `musaDeviceptr_t`, `musaFloatComplex`,
   `MUSA_VERSION`, and library names `mublas`, `mufft`, `mccl`, etc.).
2. **`cupy_musolver.h`** uses placeholder integer returns for some `svect` /
   `evect` conversions; musolver’s actual enums may differ.
3. **`murand` / `mufft` / `distributions.cuh`**: kernel API names and typedefs
   (`murand_kernel.h`, state types) need confirmation on target SDKs.
4. **`mcc` invocation** in `_compiler.py` is a minimal port of the hipcc path;
   arch flags and default includes may need to match vendor documentation.
5. **`minimum_musa_version`** in `install_build.py` is currently a trivial
   floor (`1`); raise it once CI encodes a supported toolkit.
6. **Runtime tests** (`pytest`) were not executed in this environment because of
   a broken NumPy install on the host; re-run
   `tests/install_tests/test_cupy_builder/` locally or in CI.

### Low severity

- `cupy_muxtx.h` is a **no-op** NVTX-shaped stub until a real muxtx (or
  equivalent) header is wired in `cupy_tx.h`.
- `THRUST` on MUSA uses the same “version 0” host workaround as HIP in
  `cupy_thrust.h`; device-side Thrust may need a different policy when MUSA
  ships a supported port.

## Verdict

**Conditional approval:** structure and build wiring are in place and consistent
with existing HIP/CUDA design, but **a full compile on Moore Threads hardware +
SDK is required** before calling the backend production-ready. Update library
lists, typedefs, and solver/FFT/RAND shims according to the official API
reference, then re-run this checklist.

## References

- Moore Threads MUSA programming guide (runtime, driver interoperability):
  https://docs.mthreads.com/en/musa-sdk/musa-sdk-doc-online/programming_guide/Chapter03/
- Internal checklist: `docs/musa_backend_review_checklist.md`
