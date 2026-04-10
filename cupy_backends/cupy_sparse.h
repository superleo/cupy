#ifndef INCLUDE_GUARD_CUPY_CUSPARSE_H
#define INCLUDE_GUARD_CUPY_CUSPARSE_H

#if !defined(CUPY_NO_CUDA) && !defined(CUPY_USE_HIP) \
    && !defined(CUPY_USE_MUSA)

#include "cuda/cupy_cusparse.h"

#elif defined(CUPY_USE_HIP)

#include "hip/cupy_hip_common.h"
#include "hip/cupy_hipsparse.h"

#elif defined(CUPY_USE_MUSA)

#include "musa/cupy_musa_common.h"
#include "musa/cupy_musparse.h"

#else

#include "stub/cupy_cuda_common.h"
#include "stub/cupy_cusparse.h"

#endif  // backend selection for cusparse


#endif  // INCLUDE_GUARD_CUPY_CUSPARSE_H
