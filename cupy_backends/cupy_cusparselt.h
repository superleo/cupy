#ifndef INCLUDE_GUARD_CUPY_CUSPARSELT_H
#define INCLUDE_GUARD_CUPY_CUSPARSELT_H

#if defined(CUPY_USE_HIP) || defined(CUPY_USE_MUSA)

#include "stub/cupy_cusparselt.h"

#elif !defined(CUPY_NO_CUDA)

#include <cusparseLt.h>

#else

#include "stub/cupy_cusparselt.h"

#endif // #ifndef CUPY_NO_CUDA

#endif // #ifndef INCLUDE_GUARD_CUPY_CUSPARSELT_H
