#ifndef INCLUDE_GUARD_MUSA_CUPY_CUDA_H
#define INCLUDE_GUARD_MUSA_CUPY_CUDA_H

#include "cupy_musa_common.h"
#include "cupy_muComplex.h"

extern "C" {

// Error handling
CUresult cuGetErrorName(CUresult musaError, const char** pStr) {
    *pStr = muGetErrorName(musaError);
    return CUDA_SUCCESS;
}

CUresult cuGetErrorString(CUresult musaError, const char** pStr) {
    *pStr = muGetErrorString(musaError);
    return CUDA_SUCCESS;
}

// Primary context management
CUresult cuDevicePrimaryCtxRelease(CUdevice dev) {
    return muDevicePrimaryCtxRelease(dev);
}

// Context management
CUresult cuCtxGetCurrent(CUcontext *ctx) {
    // deprecated api
    //return muCtxGetCurrent(ctx);
    return (CUresult)musaErrorUnknown;
}

CUresult cuCtxSetCurrent(CUcontext ctx) {
    // deprecated api
    //return muCtxSetCurrent(ctx);
    return (CUresult)musaErrorUnknown;
}

CUresult cuCtxCreate(CUcontext* pctx, unsigned int flags, CUdevice dev) {
    // deprecated api
    //return muCtxCreate(pctx, flags, dev);
    return (CUresult)musaErrorUnknown;
}

CUresult cuCtxDestroy(CUcontext ctx) {
    // deprecated api
    // return muCtxDestroy(ctx);
    return (CUresult)musaErrorUnknown;
}

CUresult cuCtxGetDevice(...) {
    return (CUresult)musaErrorUnknown;
}

// Module load and kernel execution
CUresult cuLinkCreate(...) {
    return (CUresult)musaErrorUnknown;
}

CUresult cuLinkAddData(...) {
    return (CUresult)musaErrorUnknown;
}

CUresult cuLinkAddFile(...) {
    return (CUresult)musaErrorUnknown;
}

CUresult cuLinkComplete(...) {
    return (CUresult)musaErrorUnknown;
}

CUresult cuLinkDestroy(...) {
    return (CUresult)musaErrorUnknown;
}

CUresult cuModuleLoad(CUmodule *module, const char *fname) {
    return muModuleLoad(module, fname);
}

CUresult cuModuleLoadData(CUmodule *module, const void *image) {
    return muModuleLoadData(module, image);
}

CUresult cuModuleUnload(CUmodule module) {
    return muModuleUnload(module);
}

CUresult cuModuleGetFunction(CUfunction *function, CUmodule module,
                             const char *kname) {
    return muModuleGetFunction(function, module, kname);
}

CUresult cuModuleGetGlobal(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod,
                           const char *name) {
    return muModuleGetGlobal(dptr, bytes, hmod, name);
}

CUresult cuLaunchKernel(CUfunction f, uint32_t gridDimX, uint32_t gridDimY,
                        uint32_t gridDimZ, uint32_t blockDimX,
                        uint32_t blockDimY, uint32_t blockDimZ,
                        uint32_t sharedMemBytes, cudaStream_t hStream,
                        void **kernelParams, void **extra) {
    return muModuleLaunchKernel(f, gridDimX, gridDimY, gridDimZ,
                                 blockDimX, blockDimY, blockDimZ,
                                 sharedMemBytes, hStream, kernelParams, extra);
}

CUresult cuLaunchCooperativeKernel(...) {
    return (CUresult)musaErrorUnknown;
}

// Function attribute
CUresult cuFuncGetAttribute(int* pi, CUfunction_attribute attrib, CUfunction hfunc) {
    return muFuncGetAttribute(pi, attrib, hfunc);
}

CUresult cuFuncSetAttribute(...) {
    return (CUresult)musaErrorUnknown;
}

// Occupancy
typedef size_t (*CUoccupancyB2DSize)(int);

CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(...) {
    return (CUresult)musaErrorUnknown;
}

CUresult cuOccupancyMaxPotentialBlockSize(...) {
    return (CUresult)musaErrorUnknown;
}

// Stream
CUresult cuStreamGetCtx(...) {
    return (CUresult)musaErrorUnknown;
}

} // extern "C"

#endif // #ifndef INCLUDE_GUARD_MUSA_CUPY_CUDA_H
