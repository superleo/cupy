#ifndef INCLUDE_GUARD_CUPY_CUTENSOR_H
#define INCLUDE_GUARD_CUPY_CUTENSOR_H

#if defined(CUPY_USE_HIP) || defined(CUPY_USE_MUSA)

// ROCm/HIP and MUSA toolchains do not ship cuTENSOR; reuse the CUDA stubs.
#include "stub/cupy_cutensor.h"

#elif !defined(CUPY_NO_CUDA)

#include "cuda/cupy_cutensor.h"

#else

#include "stub/cupy_cutensor.h"

#endif // #ifndef CUPY_NO_CUDA

#endif // #ifndef INCLUDE_GUARD_CUPY_CUTENSOR_H
