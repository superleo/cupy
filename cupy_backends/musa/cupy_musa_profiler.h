#ifndef INCLUDE_GUARD_MUSA_CUPY_PROFILER_H
#define INCLUDE_GUARD_MUSA_CUPY_PROFILER_H

#include "cupy_musa_common.h"

extern "C" {

cudaError_t cudaProfilerStart() {
  return musaProfilerStart();
}

cudaError_t cudaProfilerStop() {
  return musaProfilerStop();
}

} // extern "C"

#endif // #ifndef INCLUDE_GUARD_MUSA_CUPY_PROFILER_H
