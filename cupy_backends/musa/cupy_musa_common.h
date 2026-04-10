#ifndef INCLUDE_GUARD_MUSA_CUPY_COMMON_H
#define INCLUDE_GUARD_MUSA_CUPY_COMMON_H

#include <musa_runtime_api.h>
#include <mublas_v2.h>
#include <musolver_dn.h>

#define CUDA_VERSION 0

extern "C" {

///////////////////////////////////////////////////////////////////////////////
// cuda.h
///////////////////////////////////////////////////////////////////////////////

typedef int CUdevice;
typedef musaError_t CUresult;
// Conditionally define CUDA_SUCCESS only if it's not defined
#ifndef CUDA_SUCCESS
const CUresult CUDA_SUCCESS = static_cast<CUresult>(0);
#endif
enum CUjit_option {};
enum CUjitInputType {};
enum CUarray_format {};
enum CUaddress_mode {};
enum CUfilter_mode {};


typedef musaDeviceptr_t CUdeviceptr;
struct CUlinkState_st;


typedef musaCtx_t CUcontext;
typedef musaEvent_t CUevent;
typedef musaEvent_t cudaEvent_t;
typedef musaFunction_t CUfunction;
typedef musaFunction_attribute CUfunction_attribute;
typedef musaModule_t CUmodule;
typedef musaStream_t CUstream;
typedef musaStream_t cudaStream_t;
#if MUSA_VERSION >= 40300000
typedef musaGraph_t cudaGraph_t;
typedef musaGraphNode_t cudaGraphNode_t;
typedef musaGraphExec_t cudaGraphExec_t;
#else
typedef void* cudaGraph_t;
typedef void* cudaGraphNode_t;
typedef void* cudaGraphExec_t;
#endif
typedef struct CUlinkState_st* CUlinkState;
typedef struct CUarray_st* CUarray;
struct CUDA_ARRAY_DESCRIPTOR {
    CUarray_format Format;
    size_t Height;
    unsigned int NumChannels;
    size_t Width;
};


///////////////////////////////////////////////////////////////////////////////
// cuda_runtime.h
///////////////////////////////////////////////////////////////////////////////

enum {
    cudaDevAttrComputeCapabilityMajor
        = musaDeviceAttributeComputeCapabilityMajor,
    cudaDevAttrComputeCapabilityMinor
        = musaDeviceAttributeComputeCapabilityMinor,
};

typedef musaError_t cudaError_t;
const CUresult cudaSuccess = static_cast<CUresult>(0);
const CUresult cudaErrorInvalidValue = musaErrorInvalidValue;
const CUresult cudaErrorMemoryAllocation = musaErrorMemoryAllocation;
const CUresult cudaErrorInvalidResourceHandle = musaErrorInvalidResourceHandle;
const CUresult cudaErrorContextIsDestroyed = musaErrorUnknown;  // no counterpart in MUSA
const CUresult cudaErrorPeerAccessAlreadyEnabled = musaErrorPeerAccessAlreadyEnabled;
typedef enum {} cudaDataType;
typedef musaDeviceAttribute_t cudaDeviceAttr;
typedef musaLimit_t cudaLimit;
typedef musaMemoryAdvise cudaMemoryAdvise;
typedef musaMemcpyKind cudaMemcpyKind;
typedef musaDeviceProp_t cudaDeviceProp;
typedef void* cudaMemPool_t;
enum cudaMemPoolAttr {};

typedef musaStreamCallback_t cudaStreamCallback_t;
typedef void (*cudaHostFn_t)(void* userData);
typedef musaPointerAttribute_t cudaPointerAttributes;

typedef musaChannelFormatKind cudaChannelFormatKind;
typedef musaTextureObject_t cudaTextureObject_t;
typedef musaSurfaceObject_t cudaSurfaceObject_t;
typedef musaResourceType cudaResourceType;
typedef musaTextureAddressMode cudaTextureAddressMode;
typedef musaTextureFilterMode cudaTextureFilterMode;
typedef musaTextureReadMode cudaTextureReadMode;
typedef musaResourceViewDesc cudaResourceViewDesc;
typedef musaArray_t cudaArray_t;
typedef musaExtent cudaExtent;
typedef musaPos cudaPos;
typedef musaPitchedPtr cudaPitchedPtr;
typedef musaMipmappedArray_t cudaMipmappedArray_t;
typedef musaMemcpy3DParms cudaMemcpy3DParms;
typedef musaChannelFormatDesc cudaChannelFormatDesc;
typedef musaResourceDesc cudaResourceDesc;
typedef musaTextureDesc cudaTextureDesc;

// IPC operations
typedef musaIpcMemHandle_st cudaIpcMemHandle_t;
typedef musaIpcEventHandle_st cudaIpcEventHandle_t;


///////////////////////////////////////////////////////////////////////////////
// blas & lapack (musaBLAS/rocBLAS & rocSOLVER)
///////////////////////////////////////////////////////////////////////////////

/* As of MUSA 3.5.0 (this may have started earlier) many rocSOLVER helper functions
 * are deprecated and using their counterparts from rocBLAS is recommended. In
 * particular, rocSOLVER simply uses rocBLAS's handle for its API calls. This means
 * they are much more integrated than cuBLAS and cuSOLVER do, so it is better to
 * put all of the relevant function in one place.
 */

// TODO(leofang): investigate if we should just remove the musaBLAS layer and use
// rocBLAS directly, since we need to expose its handle anyway


typedef mublasHandle_t cublasHandle_t;

typedef mublasDiagType_t cublasDiagType_t;
typedef mublasFillMode_t cublasFillMode_t;
typedef mublasOperation_t cublasOperation_t;
typedef mublasPointerMode_t cublasPointerMode_t;
typedef mublasSideMode_t cublasSideMode_t;
typedef enum {} cublasGemmAlgo_t;
typedef enum {} cublasMath_t;
typedef int cudaDataType_t;
typedef mublasStatus_t cublasStatus_t;

// TODO(leofang): as of MUSA 3.5.0 this does not exist yet
typedef enum {} cublasComputeType_t;

typedef mublas_status cusolverStatus_t;
typedef mublas_handle cusolverDnHandle_t;


///////////////////////////////////////////////////////////////////////////////
// library_types.h
// (needed for supporting cusolver)
///////////////////////////////////////////////////////////////////////////////

typedef enum libraryPropertyType_t {
    MAJOR_VERSION,
    MINOR_VERSION,
    PATCH_LEVEL
} libraryPropertyType;

} // extern "C"

#endif // #ifndef INCLUDE_GUARD_MUSA_CUPY_COMMON_H
