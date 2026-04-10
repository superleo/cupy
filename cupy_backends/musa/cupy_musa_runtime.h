#ifndef INCLUDE_GUARD_MUSA_CUPY_RUNTIME_H
#define INCLUDE_GUARD_MUSA_CUPY_RUNTIME_H

#include <musa_runtime_api.h>
#include "cupy_musa_common.h"

extern "C" {

bool hip_environment = false;
bool musa_environment = true;

// Error handling
const char* cudaGetErrorName(cudaError_t musaError) {
    return musaGetErrorName(musaError);
}

const char* cudaGetErrorString(cudaError_t musaError) {
    return musaGetErrorString(musaError);
}

cudaError_t cudaGetLastError() {
    return musaGetLastError();
}


// Initialization
cudaError_t cudaDriverGetVersion(int *driverVersion) {
    return musaDriverGetVersion(driverVersion);
}

cudaError_t cudaRuntimeGetVersion(int *runtimeVersion) {
    return musaRuntimeGetVersion(runtimeVersion);
}


// CUdevice operations
cudaError_t cudaGetDevice(int *deviceId) {
    return musaGetDevice(deviceId);
}

cudaError_t cudaDeviceGetAttribute(int* pi, cudaDeviceAttr attr,
                                   int deviceId) {
    return musaDeviceGetAttribute(pi, attr, deviceId);
}

cudaError_t cudaDeviceGetByPCIBusId(int *device, const char *pciBusId) {
    return musaDeviceGetByPCIBusId(device, pciBusId);
}

cudaError_t cudaDeviceGetPCIBusId(char *pciBusId, int len, int device) {
    return musaDeviceGetPCIBusId(pciBusId, len, device);
}

cudaError_t cudaGetDeviceCount(int *count) {
    return musaGetDeviceCount(count);
}

cudaError_t cudaSetDevice(int deviceId) {
    return musaSetDevice(deviceId);
}

cudaError_t cudaDeviceSynchronize() {
    return musaDeviceSynchronize();
}

cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int deviceId,
                                    int peerDeviceId) {
    return musaDeviceCanAccessPeer(canAccessPeer, deviceId, peerDeviceId);
}

cudaError_t cudaDeviceEnablePeerAccess(int peerDeviceId, unsigned int flags) {
    return musaDeviceEnablePeerAccess(peerDeviceId, flags);
}

cudaError_t cudaDeviceDisablePeerAccess(int peerDeviceId) {
    return musaDeviceDisablePeerAccess(peerDeviceId);
}

cudaError_t cudaDeviceGetLimit(size_t* pValue, cudaLimit limit) {
    return musaDeviceGetLimit(pValue, limit);
}

cudaError_t cudaDeviceSetLimit(cudaLimit limit, size_t value) {
    // see https://github.com/MUSA-Developer-Tools/MUSA/issues/1632
    return musaErrorUnknown;
}

// IPC operations
cudaError_t cudaIpcCloseMemHandle(void* devPtr) {
    return musaIpcCloseMemHandle(devPtr);
}

cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t* handle, cudaEvent_t event) {
    return musaErrorUnknown;

    // TODO(leofang): this is supported after MUSA-Developer-Tools/MUSA#1996 is released;
    // as of MUSA 3.5.0 it is still not supported
    //return musaIpcGetEventHandle(handle, event);
}

cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* devPtr) {
    return musaIpcGetMemHandle(handle, devPtr);
}

cudaError_t cudaIpcOpenEventHandle(cudaEvent_t* event, cudaIpcEventHandle_t handle) {
    return musaErrorUnknown;

    // TODO(leofang): this is supported after MUSA-Developer-Tools/MUSA#1996 is released;
    // as of MUSA 3.5.0 it is still not supported
    //return musaIpcOpenEventHandle(event, handle);
}

cudaError_t cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags) {
    return musaIpcOpenMemHandle(devPtr, handle, flags);
}

// Memory management
enum cudaMemAllocationType {};  // stub
enum cudaMemAllocationHandleType {};  // stub
enum cudaMemLocationType {};  // stub
struct cudaMemLocation {  // stub
    int id;
    cudaMemLocationType type;
};
struct cudaMemPoolProps {  // stub
    cudaMemAllocationType allocType;
    cudaMemAllocationHandleType handleTypes;
    struct cudaMemLocation location;
    unsigned char reserved[64];
    void* win32SecurityAttributes;
};

cudaError_t cudaMalloc(void** ptr, size_t size) {
    return musaMalloc(ptr, size);
}

cudaError_t cudaMalloc3DArray(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMallocArray(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMallocAsync(...) {
    return musaErrorUnknown;
}

cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags) {
    return musaMallocHost(ptr, size, flags);
}

cudaError_t cudaHostRegister(...) {
    return musaErrorUnknown;
}

cudaError_t cudaHostUnregister(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMallocManaged(void** ptr, size_t size, unsigned int flags) {
#if MUSA_VERSION >= 40300000
    return musaMallocManaged(ptr, size, flags);
#else
    return musaErrorUnknown;
#endif
}

int cudaFree(void* ptr) {
    return musaFree(ptr);
}

cudaError_t cudaFreeArray(...) {
    return musaErrorUnknown;
}

cudaError_t cudaFreeHost(void* ptr) {
    return musaFreeHost(ptr);
}

cudaError_t cudaFreeAsync(...) {
    return musaErrorUnknown;
}

int cudaMemGetInfo(size_t* free, size_t* total) {
    return musaMemGetInfo(free, total);
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t sizeBytes,
                       musaMemcpyKind kind) {
    return musaMemcpy(dst, src, sizeBytes, kind);
}

cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t sizeBytes,
                            cudaMemcpyKind kind, cudaStream_t stream) {
    return musaMemcpyAsync(dst, src, sizeBytes, kind, stream);
}

cudaError_t cudaMemcpyPeer(void* dst, int dstDeviceId, const void* src,
                           int srcDeviceId, size_t sizeBytes) {
    return musaMemcpyPeer(dst, dstDeviceId, src, srcDeviceId, sizeBytes);
}

cudaError_t cudaMemcpyPeerAsync(void* dst, int dstDevice, const void* src,
                                int srcDevice, size_t sizeBytes,
                                cudaStream_t stream) {
    return musaMemcpyPeerAsync(dst, dstDevice, src, srcDevice, sizeBytes,
                              stream);
}

cudaError_t cudaMemcpy2D(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemcpy2DAsync(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemcpy2DFromArray(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemcpy2DFromArrayAsync(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemcpy2DToArray(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemcpy2DToArrayAsync(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemcpy3D(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemcpy3DAsync(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemset(void* dst, int value, size_t sizeBytes) {
    return musaMemset(dst, value, sizeBytes);
}

cudaError_t cudaMemsetAsync(void* dst, int value, size_t sizeBytes,
                            cudaStream_t stream) {
    return musaMemsetAsync(dst, value, sizeBytes, stream);
}

cudaError_t cudaMemAdvise(const void *devPtr, size_t count,
                          cudaMemoryAdvise advice, int device) {
#if MUSA_VERSION >= 40300000
    return musaMemAdvise(devPtr, count, advice, device);
#else
    return musaErrorUnknown;
#endif
}

cudaError_t cudaMemPrefetchAsync(const void *devPtr, size_t count,
				 int dstDevice, cudaStream_t stream) {
#if MUSA_VERSION >= 40300000
    return musaMemPrefetchAsync(devPtr, count, dstDevice, stream);
#else
    return musaErrorUnknown;
#endif
}

cudaError_t cudaPointerGetAttributes(cudaPointerAttributes *attributes,
                                     const void* ptr) {
    cudaError_t status = musaPointerGetAttributes(attributes, ptr);
    if (status == cudaSuccess) {
#if MUSA_VERSION >= 60000000
        switch (attributes->type) {
            case 0 /* musaMemoryTypeHost */:
                attributes->type = (musaMemoryType)1; /* cudaMemoryTypeHost */
                return status;
            case 1 /* musaMemoryTypeDevice */:
                attributes->type = (musaMemoryType)2; /* cudaMemoryTypeDevice */
                return status;
#else
       switch (attributes->memoryType) {
            case 0 /* musaMemoryTypeHost */:
                attributes->memoryType = (musaMemoryType)1; /* cudaMemoryTypeHost */
                return status;
            case 1 /* musaMemoryTypeDevice */:
                attributes->memoryType = (musaMemoryType)2; /* cudaMemoryTypeDevice */
                return status;
#endif
            default:
                /* we don't care the rest of possibilities */
                return status;
        }
#if MUSA_VERSION < 60000000
    // #8335
    } else if (status == cudaErrorInvalidValue) {
        attributes->memoryType = (musaMemoryType)0; /* cudaMemoryTypeUnregistered */
        return cudaSuccess;
#endif
    } else {
        return status;
    }
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp *prop, int device) {
    return musaGetDeviceProperties(prop, device);
}

cudaError_t cudaMallocFromPoolAsync(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemPoolCreate(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemPoolDestroy(...) {
    return musaErrorUnknown;
}

cudaError_t cudaDeviceGetDefaultMemPool(...) {
    return musaErrorUnknown;
}

cudaError_t cudaDeviceGetMemPool(...) {
    return musaErrorUnknown;
}

cudaError_t cudaDeviceSetMemPool(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemPoolTrimTo(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemPoolGetAttribute(...) {
    return musaErrorUnknown;
}

cudaError_t cudaMemPoolSetAttribute(...) {
    return musaErrorUnknown;
}


// Stream and Event
#if MUSA_VERSION >= 40300000
typedef musaStreamCaptureMode cudaStreamCaptureMode;
typedef musaStreamCaptureStatus cudaStreamCaptureStatus;
#else
enum cudaStreamCaptureMode {};
enum cudaStreamCaptureStatus {};
#endif

cudaError_t cudaStreamCreate(cudaStream_t *stream) {
    return musaStreamCreate(stream);
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t *stream,
                                      unsigned int flags) {
    return musaStreamCreateWithFlags(stream, flags);
}

cudaError_t cudaStreamCreateWithPriority(cudaStream_t *stream,
                                         unsigned int flags,
                                         int priority) {
    return musaStreamCreateWithPriority(stream, flags, priority);
}

cudaError_t cudaStreamGetFlags(cudaStream_t stream, unsigned int *flags) {
    return musaStreamGetFlags(stream, flags);
}

cudaError_t cudaStreamGetPriority(cudaStream_t stream, int *priority) {
    return musaStreamGetPriority(stream, priority);
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    return musaStreamDestroy(stream);
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    return musaStreamSynchronize(stream);
}

cudaError_t cudaStreamAddCallback(cudaStream_t stream,
                                  cudaStreamCallback_t callback,
                                  void *userData, unsigned int flags) {
    return musaStreamAddCallback(stream, callback, userData, flags);
}

cudaError_t cudaStreamQuery(cudaStream_t stream) {
    return musaStreamQuery(stream);
}

cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event,
                                unsigned int flags) {
    return musaStreamWaitEvent(stream, event, flags);
}

cudaError_t cudaEventCreate(cudaEvent_t* event) {
    return musaEventCreate(event);
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned flags) {
    return musaEventCreateWithFlags(event, flags);
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
    return musaEventDestroy(event);
}

cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start,
                                 cudaEvent_t stop){
    return musaEventElapsedTime(ms, start, stop);
}

cudaError_t cudaEventQuery(cudaEvent_t event) {
    return musaEventQuery(event);
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    return musaEventRecord(event, stream);
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    return musaEventSynchronize(event);
}

cudaError_t cudaStreamBeginCapture(cudaStream_t stream,
                                   cudaStreamCaptureMode mode) {
#if MUSA_VERSION >= 40300000
    return musaStreamBeginCapture(stream, mode);
#else
    return musaErrorUnknown;
#endif
}

cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) {
#if MUSA_VERSION >= 40300000
    return musaStreamEndCapture(stream, pGraph);
#else
    return musaErrorUnknown;
#endif
}

cudaError_t cudaStreamIsCapturing(cudaStream_t stream,
                                  cudaStreamCaptureStatus* pCaptureStatus) {
#if MUSA_VERSION >= 50000000
    return musaStreamIsCapturing(stream, pCaptureStatus);
#else
    return musaErrorUnknown;
#endif
}

cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData) {
#if MUSA_VERSION >= 50400000
    return musaLaunchHostFunc(stream, fn, userData);
#else
    return musaErrorUnknown;
#endif
}

cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream,
                                     cudaStreamCaptureStatus* pCaptureStatus,
                                     unsigned long long* pId) {
#if MUSA_VERSION >= 50000000
    return musaStreamGetCaptureInfo(stream, pCaptureStatus, pId);
#else
    return musaErrorUnknown;
#endif
}

cudaError_t cudaStreamGetCaptureInfo_v2(cudaStream_t stream,
                                        cudaStreamCaptureStatus* pCaptureStatus,
                                        unsigned long long* pId,
                                        cudaGraph_t* pGraph,
                                        const cudaGraphNode_t** ppDependencies,
                                        size_t* pNumDependencies) {
#if MUSA_VERSION >= 50000000
    return musaStreamGetCaptureInfo_v2(stream, pCaptureStatus, pId,
                                      pGraph, ppDependencies, pNumDependencies);
#else
    return musaErrorUnknown;
#endif
}

cudaError_t cudaStreamBeginCaptureToGraph(cudaStream_t stream,
                                          cudaGraph_t graph,
                                          cudaStreamCaptureMode mode) {
#if defined(musaStreamBeginCaptureToGraph)
    return musaStreamBeginCaptureToGraph(stream, graph, mode);
#else
    return musaErrorUnknown;
#endif
}


// Texture
cudaError_t cudaCreateTextureObject(...) {
    return cudaSuccess;
}

cudaError_t cudaDestroyTextureObject(...) {
    return cudaSuccess;
}

cudaError_t cudaGetChannelDesc(...) {
    return cudaSuccess;
}

cudaError_t cudaGetTextureObjectResourceDesc(...) {
    return cudaSuccess;
}

cudaError_t cudaGetTextureObjectTextureDesc(...) {
    return cudaSuccess;
}

cudaExtent make_cudaExtent(...) {
    cudaExtent ex = {};
    return ex;
}

cudaPitchedPtr make_cudaPitchedPtr(...) {
    cudaPitchedPtr ptr = {};
    return ptr;
}

cudaPos make_cudaPos(...) {
    cudaPos pos = {};
    return pos;
}

// Surface
cudaError_t cudaCreateSurfaceObject(cudaSurfaceObject_t* pSurfObject,
                                    const cudaResourceDesc* pResDesc) {
    return musaCreateSurfaceObject(pSurfObject, pResDesc);
}

cudaError_t cudaDestroySurfaceObject(cudaSurfaceObject_t surfObject) {
    return musaDestroySurfaceObject(surfObject);
}

// CUDA Graph
cudaError_t cudaGraphInstantiate(
	cudaGraphExec_t* pGraphExec,
	cudaGraph_t graph,
	cudaGraphNode_t* pErrorNode,
	char* pLogBuffer,
	size_t bufferSize) {
#if MUSA_VERSION >= 40300000
    return musaGraphInstantiate(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize);
#else
    return musaErrorUnknown;
#endif
}

cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
#if MUSA_VERSION >= 40300000
    return musaGraphDestroy(graph);
#else
    return musaErrorUnknown;
#endif
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
#if MUSA_VERSION >= 40300000
    return musaGraphExecDestroy(graphExec);
#else
    return musaErrorUnknown;
#endif
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
#if MUSA_VERSION >= 40300000
    return musaGraphLaunch(graphExec, stream);
#else
    return musaErrorUnknown;
#endif
}

cudaError_t cudaGraphUpload(...) {
    return musaErrorUnknown;
}

cudaError_t cudaGraphDebugDotPrint(cudaGraph_t graph, const char* path, unsigned int flags) {
#if MUSA_VERSION >= 50500000
    return musaGraphDebugDotPrint(graph, path, flags);
#else
    return musaErrorUnknown;
#endif
}

} // extern "C"

#endif // #ifndef INCLUDE_GUARD_MUSA_CUPY_RUNTIME_H
