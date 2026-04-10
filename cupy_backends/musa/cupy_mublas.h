#ifndef INCLUDE_GUARD_MUSA_CUPY_MUBLAS_H
#define INCLUDE_GUARD_MUSA_CUPY_MUBLAS_H

#include "cupy_musa_common.h"
#include <mublas_v2.h>
#include <musa_version.h>  // for MUSA_VERSION
#include <stdexcept>  // for gcc 10


#if MUSA_VERSION >= 70000000  // MUSA 7 renamed mublas*Complex to hip*Complex
#  if defined(__MUSA_PLATFORM_LEGACY__) || defined(__MUSA_PLATFORM_MT__)
#define mublasDoubleComplex musaDoubleComplex
#define mublasComplex musaFloatComplex
#define mublasDatatype_t musaDataType
#endif
#else
#define convert_mublasComputeType_t convert_mublasDatatype_t

#endif
extern "C" {

///////////////////////////////////////////////////////////////////////////////
// blas & lapack (musaBLAS/rocBLAS & rocSOLVER)
///////////////////////////////////////////////////////////////////////////////

/* As of MUSA 3.5.0 (this may have started earlier) many rocSOLVER helper functions
 * are deprecated and using their counterparts from rocBLAS is recommended. In
 * particular, rocSOLVER simply uses rocBLAS's handle for its API calls. This means
 * they are much more integrated than cuBLAS and cuSOLVER are, so it is better to
 * put all of the relevant function in one place.
 */

// TODO(leofang): investigate if we should just remove the musaBLAS layer and use
// rocBLAS directly, since we need to expose its handle anyway


/* ---------- helpers ---------- */
static mublasOperation_t convert_mublasOperation_t(cublasOperation_t op) {
    return static_cast<mublasOperation_t>(static_cast<int>(op) + 111);
}

static mublasFillMode_t convert_mublasFillMode_t(cublasFillMode_t mode) {
    switch(static_cast<int>(mode)) {
        case 0 /* CUBLAS_FILL_MODE_LOWER */: return MUBLAS_FILL_MODE_LOWER;
        case 1 /* CUBLAS_FILL_MODE_UPPER */: return MUBLAS_FILL_MODE_UPPER;
        default: throw std::runtime_error("unrecognized mode");
    }
}

static mublasDiagType_t convert_mublasDiagType_t(cublasDiagType_t type) {
    return static_cast<mublasDiagType_t>(static_cast<int>(type) + 131);
}

static mublasSideMode_t convert_mublasSideMode_t(cublasSideMode_t mode) {
    return static_cast<mublasSideMode_t>(static_cast<int>(mode) + 141);
}

static mublasDatatype_t convert_mublasDatatype_t(cudaDataType_t type) {
    switch(static_cast<int>(type)) {
        case 0 /* CUDA_R_32F */: return MUBLAS_R_32F;
        case 1 /* CUDA_R_64F */: return MUBLAS_R_64F;
        case 2 /* CUDA_R_16F */: return MUBLAS_R_16F;
        case 3 /* CUDA_R_8I */ : return MUBLAS_R_8I;
        case 4 /* CUDA_C_32F */: return MUBLAS_C_32F;
        case 5 /* CUDA_C_64F */: return MUBLAS_C_64F;
        case 6 /* CUDA_C_16F */: return MUBLAS_C_16F;
        case 7 /* CUDA_C_8I */ : return MUBLAS_C_8I;
        case 8 /* CUDA_R_8U */ : return MUBLAS_R_8U;
        case 9 /* CUDA_C_8U */ : return MUBLAS_C_8U;
        default: throw std::runtime_error("unrecognized type");
    }
}


#if MUSA_VERSION >= 70000000
#  if defined(__MUSA_PLATFORM_LEGACY__) || defined(__MUSA_PLATFORM_MT__)
static mublasComputeType_t convert_mublasComputeType_t(cudaDataType_t type) {
    switch(type)
    {
        case 2:   // CUDA_R_16F
        case 14:  // CUDA_R_16BF
        case 0:   // CUDA_R_32F
        case 4:   // CUDA_C_32F
            return MUBLAS_COMPUTE_32F;
        case 1:   // CUDA_R_64F
        case 5:   // CUDA_C_64F
            return MUBLAS_COMPUTE_64F;
        case 10:  // CUDA_R_32I
        case 11:  // CUDA_C_32I
            return MUBLAS_COMPUTE_32I;
        default:
            throw std::invalid_argument(
                "unsupported cudaDataType_t for mublasComputeType_t: " + std::to_string(type));
    }
}
#endif
#endif

// Context
cublasStatus_t cublasCreate(cublasHandle_t* handle) {
    return mublasCreate(handle);
}

cublasStatus_t cublasDestroy(cublasHandle_t handle) {
    return mublasDestroy(handle);
}

cublasStatus_t cublasGetVersion(cublasHandle_t handle, int *version) {
    // We use the rocBLAS version here because 1. it is the underlying workhorse,
    // and 2. we might get rid of the musaBLAS layer at some point (see TODO above).
    // ex: the rocBLAS version string is 2.22.0.2367-b2cceba in MUSA 3.5.0
    *version = MUSA_VERSION;
    return MUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetPointerMode(cublasHandle_t handle, cublasPointerMode_t mode) {
    return mublasSetPointerMode(handle, mode);
}

cublasStatus_t cublasGetPointerMode(cublasHandle_t handle, cublasPointerMode_t *mode) {
    return mublasGetPointerMode(handle, mode);
}

// Stream
cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t streamId) {
    return mublasSetStream(handle, streamId);
}

cublasStatus_t cublasGetStream(cublasHandle_t handle, cudaStream_t *streamId) {
    return mublasGetStream(handle, streamId);
}

// Math Mode
cublasStatus_t cublasSetMathMode(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cublasStatus_t cublasGetMathMode(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

// BLAS Level 1
cublasStatus_t cublasIsamax(cublasHandle_t handle, int n, const float *x, int incx, int *result) {
    return mublasIsamax(handle, n, x, incx, result);
}

cublasStatus_t cublasIdamax(cublasHandle_t handle, int n, const double *x, int incx, int *result) {
    return mublasIdamax(handle, n, x, incx, result);
}

cublasStatus_t cublasIcamax(cublasHandle_t handle, int n, const cuComplex *x, int incx, int *result) {
    return mublasIcamax(handle, n, reinterpret_cast<const mublasComplex*>(x), incx, result);
}

cublasStatus_t cublasIzamax(cublasHandle_t handle, int n, const cuDoubleComplex *x, int incx, int *result) {
    return mublasIzamax(handle, n, reinterpret_cast<const mublasDoubleComplex*>(x), incx, result);
}

cublasStatus_t cublasIsamin(cublasHandle_t handle, int n, float* x, int incx, int* result) {
    return mublasIsamin(handle, n, x, incx, result);
}

cublasStatus_t cublasIdamin(cublasHandle_t handle, int n, const double *x, int incx, int *result) {
    return mublasIdamin(handle, n, x, incx, result);
}

cublasStatus_t cublasIcamin(cublasHandle_t handle, int n, const cuComplex *x, int incx, int *result) {
    return mublasIcamin(handle, n, reinterpret_cast<const mublasComplex*>(x), incx, result);
}

cublasStatus_t cublasIzamin(cublasHandle_t handle, int n, const cuDoubleComplex *x, int incx, int *result) {
    return mublasIzamin(handle, n, reinterpret_cast<const mublasDoubleComplex*>(x), incx, result);
}

cublasStatus_t cublasSasum(cublasHandle_t handle, int n, float* x, int incx, float* result) {
    return mublasSasum(handle, n, x, incx, result);
}

cublasStatus_t cublasDasum(cublasHandle_t handle, int n, double* x, int incx, double* result) {
    return mublasDasum(handle, n, x, incx, result);
}

cublasStatus_t cublasScasum(cublasHandle_t handle, int n, cuComplex* x, int incx, float* result) {
    return mublasScasum(handle, n, reinterpret_cast<const mublasComplex*>(x), incx, result);
}

cublasStatus_t cublasDzasum(cublasHandle_t handle, int n, cuDoubleComplex* x, int incx, double* result) {
    return mublasDzasum(handle, n, reinterpret_cast<const mublasDoubleComplex*>(x), incx, result);
}

cublasStatus_t cublasSaxpy(cublasHandle_t handle, int n, float* alpha, float* x, int incx, float* y, int incy) {
    return mublasSaxpy(handle, n, alpha, x, incx, y, incy);
}

cublasStatus_t cublasDaxpy(cublasHandle_t handle, int n, double* alpha, double* x, int incx, double* y, int incy) {
    return mublasDaxpy(handle, n, alpha, x, incx, y, incy);
}

cublasStatus_t cublasCaxpy(cublasHandle_t handle, int n, cuComplex* alpha, cuComplex* x, int incx, cuComplex* y, int incy) {
    return mublasCaxpy(handle, n,
                        reinterpret_cast<const mublasComplex*>(alpha),
                        reinterpret_cast<const mublasComplex*>(x), incx,
                        reinterpret_cast<mublasComplex*>(y), incy);
}

cublasStatus_t cublasZaxpy(cublasHandle_t handle, int n, cuDoubleComplex* alpha, cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy) {
    return mublasZaxpy(handle, n,
                        reinterpret_cast<const mublasDoubleComplex*>(alpha),
                        reinterpret_cast<const mublasDoubleComplex*>(x), incx,
                        reinterpret_cast<mublasDoubleComplex*>(y), incy);
}

cublasStatus_t cublasSdot(cublasHandle_t handle, int n, float* x, int incx, float* y, int incy, float* result) {
    return mublasSdot(handle, n, x, incx, y, incy, result);
}

cublasStatus_t cublasDdot(cublasHandle_t handle, int n, double* x, int incx, double* y, int incy, double* result) {
    return mublasDdot(handle, n, x, incx, y, incy, result);
}

cublasStatus_t cublasCdotu(cublasHandle_t handle, int n, cuComplex* x, int incx, cuComplex* y,
                           int incy, cuComplex* result) {
    return mublasCdotu(handle, n,
                        reinterpret_cast<const mublasComplex*>(x), incx,
                        reinterpret_cast<const mublasComplex*>(y), incy,
                        reinterpret_cast<mublasComplex*>(result));
}

cublasStatus_t cublasCdotc(cublasHandle_t handle, int n, cuComplex* x, int incx, cuComplex* y,
                           int incy, cuComplex* result) {
    return mublasCdotc(handle, n,
                        reinterpret_cast<const mublasComplex*>(x), incx,
                        reinterpret_cast<const mublasComplex*>(y), incy,
                        reinterpret_cast<mublasComplex*>(result));
}

cublasStatus_t cublasZdotu(cublasHandle_t handle, int n, cuDoubleComplex* x, int incx, cuDoubleComplex* y,
                           int incy, cuDoubleComplex* result) {
    return mublasZdotu(handle, n,
                        reinterpret_cast<const mublasDoubleComplex*>(x), incx,
                        reinterpret_cast<const mublasDoubleComplex*>(y), incy,
                        reinterpret_cast<mublasDoubleComplex*>(result));
}

cublasStatus_t cublasZdotc(cublasHandle_t handle, int n, cuDoubleComplex* x, int incx, cuDoubleComplex* y,
                           int incy, cuDoubleComplex* result) {
    return mublasZdotc(handle, n,
                        reinterpret_cast<const mublasDoubleComplex*>(x), incx,
                        reinterpret_cast<const mublasDoubleComplex*>(y), incy,
                        reinterpret_cast<mublasDoubleComplex*>(result));
}

cublasStatus_t cublasSnrm2(cublasHandle_t handle, int n, float* x, int incx, float* result) {
    return mublasSnrm2(handle, n, x, incx, result);
}

cublasStatus_t cublasDnrm2(cublasHandle_t handle, int n, double* x, int incx, double* result) {
    return mublasDnrm2(handle, n, x, incx, result);
}

cublasStatus_t cublasScnrm2(cublasHandle_t handle, int n, cuComplex* x, int incx, float* result) {
    return mublasScnrm2(handle, n, reinterpret_cast<const mublasComplex*>(x), incx, result);
}

cublasStatus_t cublasDznrm2(cublasHandle_t handle, int n, cuDoubleComplex* x, int incx, double* result) {
    return mublasDznrm2(handle, n, reinterpret_cast<const mublasDoubleComplex*>(x), incx, result);
}

cublasStatus_t cublasSscal(cublasHandle_t handle, int n, float* alpha, float* x, int incx) {
    return mublasSscal(handle, n, alpha, x, incx);
}

cublasStatus_t cublasDscal(cublasHandle_t handle, int n, double* alpha, double* x, int incx) {
    return mublasDscal(handle, n, alpha, x, incx);
}

cublasStatus_t cublasCscal(cublasHandle_t handle, int n, cuComplex* alpha, cuComplex* x, int incx) {
    return mublasCscal(handle, n, reinterpret_cast<const mublasComplex*>(alpha), reinterpret_cast<mublasComplex*>(x), incx);
}

cublasStatus_t cublasCsscal(cublasHandle_t handle, int n, float* alpha, cuComplex* x, int incx) {
    return mublasCsscal(handle, n, alpha, reinterpret_cast<mublasComplex*>(x), incx);
}

cublasStatus_t cublasZscal(cublasHandle_t handle, int n, cuDoubleComplex* alpha, cuDoubleComplex* x, int incx) {
    return mublasZscal(handle, n, reinterpret_cast<const mublasDoubleComplex*>(alpha), reinterpret_cast<mublasDoubleComplex*>(x), incx);
}

cublasStatus_t cublasZdscal(cublasHandle_t handle, int n, double* alpha, cuDoubleComplex* x, int incx) {
    return mublasZdscal(handle, n, alpha, reinterpret_cast<mublasDoubleComplex*>(x), incx);
}


// BLAS Level 2
cublasStatus_t cublasSgemv(cublasHandle_t handle, cublasOperation_t trans, int m, int n, float* alpha,
                           float* A, int lda, float* x, int incx, float* beta,
                           float* y, int incy) {
    return mublasSgemv(handle, convert_mublasOperation_t(trans), m, n,
                        alpha, A, lda, x, incx, beta, y, incy);
}

cublasStatus_t cublasDgemv(cublasHandle_t handle, cublasOperation_t trans, int m, int n, double* alpha,
                           double* A, int lda, double* x, int incx, double* beta,
                           double* y, int incy) {
    return mublasDgemv(handle, convert_mublasOperation_t(trans), m, n,
                        alpha, A, lda, x, incx, beta, y, incy);
}

cublasStatus_t cublasCgemv(cublasHandle_t handle, cublasOperation_t trans, int m, int n, cuComplex* alpha,
                           cuComplex* A, int lda, cuComplex* x, int incx, cuComplex* beta,
                           cuComplex* y, int incy) {
    return mublasCgemv(handle, convert_mublasOperation_t(trans), m, n,
                        reinterpret_cast<const mublasComplex*>(alpha),
                        reinterpret_cast<const mublasComplex*>(A), lda,
                        reinterpret_cast<const mublasComplex*>(x), incx,
                        reinterpret_cast<const mublasComplex*>(beta),
                        reinterpret_cast<mublasComplex*>(y), incy);
}

cublasStatus_t cublasZgemv(cublasHandle_t handle, cublasOperation_t trans, int m, int n, cuDoubleComplex* alpha,
                           cuDoubleComplex* A, int lda, cuDoubleComplex* x, int incx,
                           cuDoubleComplex* beta, cuDoubleComplex* y, int incy) {
    return mublasZgemv(handle, convert_mublasOperation_t(trans), m, n,
                        reinterpret_cast<const mublasDoubleComplex*>(alpha),
                        reinterpret_cast<const mublasDoubleComplex*>(A), lda,
                        reinterpret_cast<const mublasDoubleComplex*>(x), incx,
                        reinterpret_cast<const mublasDoubleComplex*>(beta),
                        reinterpret_cast<mublasDoubleComplex*>(y), incy);
}

cublasStatus_t cublasSger(cublasHandle_t handle, int m, int n, float* alpha, float* x, int incx,
                          float* y, int incy, float* A, int lda) {
    return mublasSger(handle, m, n, alpha, x, incx, y, incy, A, lda);
}

cublasStatus_t cublasDger(cublasHandle_t handle, int m, int n, double* alpha, double* x,
                          int incx, double* y, int incy, double* A, int lda) {
    return mublasDger(handle, m, n, alpha, x, incx, y, incy, A, lda);
}

cublasStatus_t cublasCgeru(cublasHandle_t handle, int m, int n, cuComplex* alpha, cuComplex* x,
                           int incx, cuComplex* y, int incy, cuComplex* A, int lda) {
    return mublasCgeru(handle, m, n,
                        reinterpret_cast<const mublasComplex*>(alpha),
                        reinterpret_cast<const mublasComplex*>(x), incx,
                        reinterpret_cast<const mublasComplex*>(y), incy,
                        reinterpret_cast<mublasComplex*>(A), lda);
}

cublasStatus_t cublasCgerc(cublasHandle_t handle, int m, int n, cuComplex* alpha, cuComplex* x,
                           int incx, cuComplex* y, int incy, cuComplex* A, int lda) {
    return mublasCgerc(handle, m, n,
                        reinterpret_cast<const mublasComplex*>(alpha),
                        reinterpret_cast<const mublasComplex*>(x), incx,
                        reinterpret_cast<const mublasComplex*>(y), incy,
                        reinterpret_cast<mublasComplex*>(A), lda);
}

cublasStatus_t cublasZgeru(cublasHandle_t handle, int m, int n, cuDoubleComplex* alpha,
                           cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy,
                           cuDoubleComplex* A, int lda) {
    return mublasZgeru(handle, m, n,
                        reinterpret_cast<const mublasDoubleComplex*>(alpha),
                        reinterpret_cast<const mublasDoubleComplex*>(x), incx,
                        reinterpret_cast<const mublasDoubleComplex*>(y), incy,
                        reinterpret_cast<mublasDoubleComplex*>(A), lda);
}

cublasStatus_t cublasZgerc(cublasHandle_t handle, int m, int n, cuDoubleComplex* alpha,
                           cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy,
                           cuDoubleComplex* A, int lda) {
    return mublasZgerc(handle, m, n,
                        reinterpret_cast<const mublasDoubleComplex*>(alpha),
                        reinterpret_cast<const mublasDoubleComplex*>(x), incx,
                        reinterpret_cast<const mublasDoubleComplex*>(y), incy,
                        reinterpret_cast<mublasDoubleComplex*>(A), lda);
}

cublasStatus_t cublasSsbmv(cublasHandle_t handle, cublasFillMode_t uplo, int n, int k,
                           const float* alpha, const float* A, int lda,
                           const float* x, int incx,
                           const float* beta, float* y, int incy) {
    return mublasSsbmv(handle, convert_mublasFillMode_t(uplo), n, k,
                        alpha, A, lda, x, incx, beta, y, incy);
}

cublasStatus_t cublasDsbmv(cublasHandle_t handle, cublasFillMode_t uplo, int n, int k,
                           const double* alpha, const double* A, int lda,
                           const double* x, int incx,
                           const double* beta, double* y, int incy) {
    return mublasDsbmv(handle, convert_mublasFillMode_t(uplo), n, k,
        alpha, A, lda, x, incx, beta, y, incy);
}


// BLAS Level 3
cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                          int m, int n, int k, const void* alpha,
                                          const void* A, cudaDataType Atype, int lda, long long int strideA,
                                          const void* B, cudaDataType Btype, int ldb, long long int strideB,
                                          const void* beta,
                                          void* C, cudaDataType Ctype, int ldc, long long int strideC,
                                          int batchCount, cudaDataType_t computeType, cublasGemmAlgo_t algo) {
    if (algo != -1) { // must be CUBLAS_GEMM_DEFAULT
        return MUBLAS_STATUS_NOT_SUPPORTED;
    }
    return mublasGemmStridedBatchedEx(handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb),
                                       m, n, k, alpha,
                                       A, convert_mublasDatatype_t(Atype), lda, strideA,
                                       B, convert_mublasDatatype_t(Btype), ldb, strideB,
                                       beta,
                                       C, convert_mublasDatatype_t(Ctype), ldc, strideC,
                                       batchCount, convert_mublasComputeType_t(computeType),
                                       static_cast<mublasGemmAlgo_t>(160));  // MUBLAS_GEMM_DEFAULT
}

cublasStatus_t cublasSgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                            int m, int n, int k, const float *alpha,
                            const float *A, int lda,
                            const float *B, int ldb,
                            const float *beta,
                            float *C, int ldc) {
    return mublasSgemm(handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb), m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

cublasStatus_t cublasDgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                           int m, int n, int k, const double *alpha,
                           const double *A, int lda,
                           const double *B, int ldb,
                           const double *beta, double *C, int ldc) {
    return mublasDgemm(handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb), m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}


cublasStatus_t cublasCgemm(
        cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, int k, const cuComplex *alpha,
        const cuComplex *A, int lda,
        const cuComplex *B, int ldb,
        const cuComplex *beta, cuComplex *C, int ldc)
{
    return mublasCgemm(
        handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb),
        m, n, k,
        reinterpret_cast<const mublasComplex *>(alpha),
        reinterpret_cast<const mublasComplex *>(A), lda,
        reinterpret_cast<const mublasComplex *>(B), ldb,
        reinterpret_cast<const mublasComplex *>(beta),
        reinterpret_cast<mublasComplex *>(C), ldc);
}

cublasStatus_t cublasZgemm(
        cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, int k, const cuDoubleComplex *alpha,
        const cuDoubleComplex *A, int lda,
        const cuDoubleComplex *B, int ldb,
        const cuDoubleComplex *beta, cuDoubleComplex *C, int ldc)
{
    return mublasZgemm(
        handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb),
        m, n, k,
        reinterpret_cast<const mublasDoubleComplex *>(alpha),
        reinterpret_cast<const mublasDoubleComplex *>(A), lda,
        reinterpret_cast<const mublasDoubleComplex *>(B), ldb,
        reinterpret_cast<const mublasDoubleComplex *>(beta),
        reinterpret_cast<mublasDoubleComplex *>(C), ldc);
}

cublasStatus_t cublasSgemmBatched(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, int k,  const float *alpha,
        const float *A[], int lda,
        const float *B[], int ldb,
        const float *beta,
        float *C[], int ldc, int batchCount) {
    return mublasSgemmBatched(handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb), m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batchCount);
}

cublasStatus_t cublasDgemmBatched(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, int k,  const double *alpha,
        const double *A[], int lda,
        const double *B[], int ldb,
        const double *beta,
        double *C[], int ldc, int batchCount) {
    return mublasDgemmBatched(handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb), m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batchCount);
}

cublasStatus_t cublasCgemmBatched(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, int k,  const cuComplex *alpha,
        const cuComplex *A[], int lda,
        const cuComplex *B[], int ldb,
        const cuComplex *beta,
        cuComplex *C[], int ldc, int batchCount) {
    return mublasCgemmBatched(
        handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb),
        m, n, k,
        reinterpret_cast<const mublasComplex*>(alpha),
        reinterpret_cast<const mublasComplex**>(A), lda,
        reinterpret_cast<const mublasComplex**>(B), ldb,
        reinterpret_cast<const mublasComplex*>(beta),
        reinterpret_cast<mublasComplex**>(C), ldc, batchCount);
}

cublasStatus_t cublasZgemmBatched(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, int k,  const cuDoubleComplex *alpha,
        const cuDoubleComplex *A[], int lda,
        const cuDoubleComplex *B[], int ldb,
        const cuDoubleComplex *beta,
        cuDoubleComplex *C[], int ldc, int batchCount) {
    return mublasZgemmBatched(
        handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb),
        m, n, k,
        reinterpret_cast<const mublasDoubleComplex*>(alpha),
        reinterpret_cast<const mublasDoubleComplex**>(A), lda,
        reinterpret_cast<const mublasDoubleComplex**>(B), ldb,
        reinterpret_cast<const mublasDoubleComplex*>(beta),
        reinterpret_cast<mublasDoubleComplex**>(C), ldc, batchCount);
}

cublasStatus_t cublasSgemmEx(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, int k,
        const float *alpha, const void *A, cudaDataType_t Atype, int lda,
        const void *B, cudaDataType_t Btype, int ldb, const float *beta,
        void *C, cudaDataType_t Ctype, int ldc) {
    if (Atype != 0 || Btype != 0 || Ctype != 0) {
        return MUBLAS_STATUS_NOT_SUPPORTED;
    }
    return mublasSgemm(
        handle,
        convert_mublasOperation_t(transa), convert_mublasOperation_t(transb),
        m, n, k,
        alpha, static_cast<const float*>(A), lda,
        static_cast<const float*>(B), ldb, beta,
        static_cast<float*>(C), ldc);
}

cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                            int m, int n, int k, const void *alpha,
                            const void *A, cudaDataType_t Atype, int lda,
                            const void *B, cudaDataType_t Btype, int ldb,
                            const void *beta,
                            void *C, cudaDataType_t Ctype, int ldc,
                            cudaDataType_t computetype, cublasGemmAlgo_t algo) {
    if (algo != -1) { // must be CUBLAS_GEMM_DEFAULT
        return MUBLAS_STATUS_NOT_SUPPORTED;
    }
    return mublasGemmEx(handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb),
                         m, n, k, alpha,
                         A, convert_mublasDatatype_t(Atype), lda,
                         B, convert_mublasDatatype_t(Btype), ldb,
                         beta,
                         C, convert_mublasDatatype_t(Ctype), ldc,
                         convert_mublasComputeType_t(computetype),
                         static_cast<mublasGemmAlgo_t>(160));  // MUBLAS_GEMM_DEFAULT
}

cublasStatus_t cublasGemmEx_v11(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cublasStatus_t cublasGemmStridedBatchedEx_v11(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cublasStatus_t cublasStrsm(cublasHandle_t handle, cublasSideMode_t size, cublasFillMode_t uplo, cublasOperation_t trans,
                           cublasDiagType_t diag, int m, int n, const float* alpha,
                           const float* A, int lda, float* B, int ldb) {
    return mublasStrsm(handle,
                        convert_mublasSideMode_t(size),
                        convert_mublasFillMode_t(uplo),
                        convert_mublasOperation_t(trans),
                        convert_mublasDiagType_t(diag),
                        m, n, alpha, const_cast<float*>(A), lda, B, ldb);
}

cublasStatus_t cublasDtrsm(cublasHandle_t handle, cublasSideMode_t size, cublasFillMode_t uplo, cublasOperation_t trans,
                           cublasDiagType_t diag, int m, int n, const double* alpha,
                           const double* A, int lda, double* B, int ldb) {
    return mublasDtrsm(handle,
                        convert_mublasSideMode_t(size),
                        convert_mublasFillMode_t(uplo),
                        convert_mublasOperation_t(trans),
                        convert_mublasDiagType_t(diag),
                        m, n, alpha, const_cast<double*>(A), lda, B, ldb);
}

cublasStatus_t cublasCtrsm(cublasHandle_t handle, cublasSideMode_t size, cublasFillMode_t uplo, cublasOperation_t trans,
                           cublasDiagType_t diag, int m, int n, const cuComplex* alpha,
                           const cuComplex* A, int lda, cuComplex* B, int ldb) {
    return mublasCtrsm(handle,
                        convert_mublasSideMode_t(size),
                        convert_mublasFillMode_t(uplo),
                        convert_mublasOperation_t(trans),
                        convert_mublasDiagType_t(diag),
                        m, n,
                        reinterpret_cast<const mublasComplex*>(alpha),
                        reinterpret_cast<mublasComplex*>(const_cast<cuComplex*>(A)), lda,
                        reinterpret_cast<mublasComplex*>(B), ldb);
}

cublasStatus_t cublasZtrsm(cublasHandle_t handle, cublasSideMode_t size, cublasFillMode_t uplo, cublasOperation_t trans,
                           cublasDiagType_t diag, int m, int n, const cuDoubleComplex* alpha,
                           const cuDoubleComplex* A, int lda, cuDoubleComplex* B, int ldb) {
    return mublasZtrsm(handle,
                        convert_mublasSideMode_t(size),
                        convert_mublasFillMode_t(uplo),
                        convert_mublasOperation_t(trans),
                        convert_mublasDiagType_t(diag),
                        m, n,
                        reinterpret_cast<const mublasDoubleComplex*>(alpha),
                        reinterpret_cast<mublasDoubleComplex*>(const_cast<cuDoubleComplex*>(A)), lda,
                        reinterpret_cast<mublasDoubleComplex*>(B), ldb);
}

cublasStatus_t cublasStrsmBatched(cublasHandle_t handle, cublasSideMode_t size, cublasFillMode_t uplo, cublasOperation_t trans,
                                  cublasDiagType_t diag, int m, int n, const float* alpha,
                                  const float* const A[], int lda, float* const B[], int ldb, int batchCount) {
    return mublasStrsmBatched(handle,
                               convert_mublasSideMode_t(size),
                               convert_mublasFillMode_t(uplo),
                               convert_mublasOperation_t(trans),
                               convert_mublasDiagType_t(diag),
                               m, n, alpha, const_cast<float* const*>(A), lda, const_cast<float**>(B), ldb, batchCount);
}

cublasStatus_t cublasDtrsmBatched(cublasHandle_t handle, cublasSideMode_t size, cublasFillMode_t uplo, cublasOperation_t trans,
                                  cublasDiagType_t diag, int m, int n, const double* alpha,
                                  const double* const A[], int lda, double* const B[], int ldb, int batchCount) {
    return mublasDtrsmBatched(handle,
                               convert_mublasSideMode_t(size),
                               convert_mublasFillMode_t(uplo),
                               convert_mublasOperation_t(trans),
                               convert_mublasDiagType_t(diag),
                               m, n, alpha, const_cast<double* const*>(A), lda, const_cast<double**>(B), ldb, batchCount);
}

cublasStatus_t cublasCtrsmBatched(cublasHandle_t handle, cublasSideMode_t size, cublasFillMode_t uplo, cublasOperation_t trans,
                                  cublasDiagType_t diag, int m, int n, const cuComplex* alpha,
                                  const cuComplex* const A[], int lda, cuComplex* const B[], int ldb, int batchCount) {
    return mublasCtrsmBatched(handle,
                               convert_mublasSideMode_t(size),
                               convert_mublasFillMode_t(uplo),
                               convert_mublasOperation_t(trans),
                               convert_mublasDiagType_t(diag),
                               m, n,
                               reinterpret_cast<const mublasComplex*>(alpha),
                               reinterpret_cast<mublasComplex* const*>(const_cast<cuComplex* const*>(A)), lda,
                               reinterpret_cast<mublasComplex**>(const_cast<cuComplex**>(B)), ldb, batchCount);
}

cublasStatus_t cublasZtrsmBatched(cublasHandle_t handle, cublasSideMode_t size, cublasFillMode_t uplo, cublasOperation_t trans,
                                  cublasDiagType_t diag, int m, int n, const cuDoubleComplex* alpha,
                                  const cuDoubleComplex* const A[], int lda, cuDoubleComplex* const B[], int ldb, int batchCount) {
    return mublasZtrsmBatched(handle,
                               convert_mublasSideMode_t(size),
                               convert_mublasFillMode_t(uplo),
                               convert_mublasOperation_t(trans),
                               convert_mublasDiagType_t(diag),
                               m, n,
                               reinterpret_cast<const mublasDoubleComplex*>(alpha),
                               reinterpret_cast<mublasDoubleComplex* const*>(const_cast<cuDoubleComplex* const*>(A)), lda,
                               reinterpret_cast<mublasDoubleComplex**>(const_cast<cuDoubleComplex**>(B)), ldb, batchCount);
}

cublasStatus_t cublasSsyrk(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k,
                           const float* alpha, const float* A, int lda,
                           const float* beta, float* C, int ldc) {
    return mublasSsyrk(handle, convert_mublasFillMode_t(uplo), convert_mublasOperation_t(trans), n, k,
                        alpha, A, lda, beta, C, ldc);
}

cublasStatus_t cublasDsyrk(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k, 
                           const double* alpha, const double* A, int lda,
                           const double* beta, double* C, int ldc) {
    return mublasDsyrk(handle, convert_mublasFillMode_t(uplo), convert_mublasOperation_t(trans),  n, k, 
                        alpha, A, lda, beta, C, ldc);
}

cublasStatus_t cublasCsyrk(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k,
                           const cuComplex* alpha, const cuComplex* A,int lda,
                           const cuComplex* beta, cuComplex* C, int ldc)
{
    return mublasCsyrk(handle, convert_mublasFillMode_t(uplo), convert_mublasOperation_t(trans), n, k,
                        reinterpret_cast<const mublasComplex*>(alpha),
                        reinterpret_cast<const mublasComplex*>(A), lda,
                        reinterpret_cast<const mublasComplex*>(beta),
                        reinterpret_cast<mublasComplex*>(C), ldc);
}

cublasStatus_t cublasZsyrk(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k,
                           const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda,
                           const cuDoubleComplex* beta, cuDoubleComplex* C, int ldc)
{
    return mublasZsyrk(handle, convert_mublasFillMode_t(uplo), convert_mublasOperation_t(trans), n, k,
                        reinterpret_cast<const mublasDoubleComplex*>(alpha),
                        reinterpret_cast<const mublasDoubleComplex*>(A), lda,
                        reinterpret_cast<const mublasDoubleComplex*>(beta),
                        reinterpret_cast<mublasDoubleComplex*>(C), ldc);
}

// BLAS extension
cublasStatus_t cublasSgeam(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, const float *alpha,
        const float *A, int lda, const float *beta, const float *B, int ldb,
        float *C, int ldc) {
    return mublasSgeam(handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb), m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

cublasStatus_t cublasDgeam(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, const double *alpha,
        const double *A, int lda, const double *beta, const double *B, int ldb,
        double *C, int ldc) {
    return mublasDgeam(handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb), m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

cublasStatus_t cublasCgeam(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, const cuComplex *alpha,
        const cuComplex *A, int lda, const cuComplex *beta, const cuComplex *B, int ldb,
        cuComplex *C, int ldc) {
    #if MUSA_VERSION < 307
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return mublasCgeam(handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb), m, n,
                        reinterpret_cast<const mublasComplex*>(alpha),
                        reinterpret_cast<const mublasComplex*>(A),
                        lda,
                        reinterpret_cast<const mublasComplex*>(beta),
                        reinterpret_cast<const mublasComplex*>(B),
                        ldb,
                        reinterpret_cast<mublasComplex*>(C),
                        ldc);
    #endif
}

cublasStatus_t cublasZgeam(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, const cuDoubleComplex *alpha,
        const cuDoubleComplex *A, int lda, const cuDoubleComplex *beta, const cuDoubleComplex *B, int ldb,
	    cuDoubleComplex *C, int ldc) {
    #if MUSA_VERSION < 307
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return mublasZgeam(handle, convert_mublasOperation_t(transa), convert_mublasOperation_t(transb), m, n,
                        reinterpret_cast<const mublasDoubleComplex*>(alpha),
                        reinterpret_cast<const mublasDoubleComplex*>(A),
                        lda,
                        reinterpret_cast<const mublasDoubleComplex*>(beta),
                        reinterpret_cast<const mublasDoubleComplex*>(B),
                        ldb,
                        reinterpret_cast<mublasDoubleComplex*>(C),
                        ldc);
    #endif
}

cublasStatus_t cublasSdgmm(cublasHandle_t handle, cublasSideMode_t mode, int m, int n,
                           const float *A, int lda,
                           const float *x, int incx,
                           float *C, int ldc) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return mublasSdgmm(handle, convert_mublasSideMode_t(mode), m, n, A, lda, x, incx, C, ldc);
    #endif
}

cublasStatus_t cublasDdgmm(cublasHandle_t handle, cublasSideMode_t mode, int m, int n,
                           const double *A, int lda,
                           const double *x, int incx,
                           double *C, int ldc) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return mublasDdgmm(handle, convert_mublasSideMode_t(mode), m, n, A, lda, x, incx, C, ldc);
    #endif
}

cublasStatus_t cublasCdgmm(cublasHandle_t handle, cublasSideMode_t mode, int m, int n,
                           const cuComplex *A, int lda,
                           const cuComplex *x, int incx,
                           cuComplex *C, int ldc) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return mublasCdgmm(handle, convert_mublasSideMode_t(mode), m, n,
                        reinterpret_cast<const mublasComplex*>(A), lda,
                        reinterpret_cast<const mublasComplex*>(x), incx,
                        reinterpret_cast<mublasComplex*>(C), ldc);
    #endif
}

cublasStatus_t cublasZdgmm(cublasHandle_t handle, cublasSideMode_t mode, int m, int n,
                           const cuDoubleComplex *A, int lda,
                           const cuDoubleComplex *x, int incx,
                           cuDoubleComplex *C, int ldc) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return mublasZdgmm(handle, convert_mublasSideMode_t(mode), m, n,
                        reinterpret_cast<const mublasDoubleComplex*>(A), lda,
                        reinterpret_cast<const mublasDoubleComplex*>(x), incx,
                        reinterpret_cast<mublasDoubleComplex*>(C), ldc);
    #endif
}

cublasStatus_t cublasSgetriBatched(cublasHandle_t handle,
                                   int n,
                                   const float *const A[],
                                   int lda,
                                   const int *P,
                                   float *const C[],
                                   int ldc,
                                   int *info,
                                   int batchSize) {
    #if MUSA_VERSION < 308
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return mublasSgetriBatched(handle, n, const_cast<float* const*>(A), lda, const_cast<int*>(P), C, ldc, info, batchSize);
    #endif
}

cublasStatus_t cublasDgetriBatched(cublasHandle_t handle,
                                   int n,
                                   const double *const A[],
                                   int lda,
                                   const int *P,
                                   double *const C[],
                                   int ldc,
                                   int *info,
                                   int batchSize) {
    #if MUSA_VERSION < 308
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return mublasDgetriBatched(handle, n, const_cast<double* const*>(A), lda, const_cast<int*>(P), C, ldc, info, batchSize);
    #endif
}

cublasStatus_t cublasCgetriBatched(cublasHandle_t handle,
                                   int n,
                                   const cuComplex *const A[],
                                   int lda,
                                   const int *P,
                                   cuComplex *const C[],
                                   int ldc,
                                   int *info,
                                   int batchSize) {
    #if MUSA_VERSION < 308
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return mublasCgetriBatched(handle, n,
                                reinterpret_cast<mublasComplex* const*>(const_cast<cuComplex* const*>(A)),
                                lda, const_cast<int*>(P),
                                reinterpret_cast<mublasComplex* const*>(C),
                                ldc, info, batchSize);
    #endif
}

cublasStatus_t cublasZgetriBatched(cublasHandle_t handle,
                                   int n,
                                   const cuDoubleComplex *const A[],
                                   int lda,
                                   const int *P,
                                   cuDoubleComplex *const C[],
                                   int ldc,
                                   int *info,
                                   int batchSize) {
    #if MUSA_VERSION < 308
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return mublasZgetriBatched(handle, n,
                                reinterpret_cast<mublasDoubleComplex* const*>(const_cast<cuDoubleComplex* const*>(A)),
                                lda, const_cast<int*>(P),
                                reinterpret_cast<mublasDoubleComplex* const*>(C),
                                ldc, info, batchSize);
    #endif
}

cublasStatus_t cublasSgemmStridedBatched(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, int k, const float *alpha,
        const float *A, int lda, long long bsa,
        const float *B, int ldb, long long bsb, const float *beta,
        float *C, int ldc, long long bsc, int batchCount) {
    return mublasSgemmStridedBatched(
        handle,
        convert_mublasOperation_t(transa), convert_mublasOperation_t(transb),
        m, n, k, alpha,  A, lda, bsa, B, ldb, bsb, beta, C, ldc, bsc,
        batchCount);
}

cublasStatus_t cublasDgemmStridedBatched(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, int k, const double *alpha,
        const double *A, int lda, long long bsa,
        const double *B, int ldb, long long bsb, const double *beta,
        double *C, int ldc, long long bsc, int batchCount) {
    return mublasDgemmStridedBatched(
        handle,
        convert_mublasOperation_t(transa), convert_mublasOperation_t(transb),
        m, n, k, alpha,  A, lda, bsa, B, ldb, bsb, beta, C, ldc, bsc,
        batchCount);
}

cublasStatus_t cublasCgemmStridedBatched(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, int k, const cuComplex *alpha,
        const cuComplex *A, int lda, long long bsa,
        const cuComplex *B, int ldb, long long bsb,
        const cuComplex *beta,
        cuComplex *C, int ldc, long long bsc, int batchCount) {
    return mublasCgemmStridedBatched(
        handle,
        convert_mublasOperation_t(transa), convert_mublasOperation_t(transb),
        m, n, k,
        reinterpret_cast<const mublasComplex *>(alpha),
        reinterpret_cast<const mublasComplex *>(A), lda, bsa,
        reinterpret_cast<const mublasComplex *>(B), ldb, bsb,
        reinterpret_cast<const mublasComplex *>(beta),
        reinterpret_cast<mublasComplex *>(C), ldc, bsc,
        batchCount);
}

cublasStatus_t cublasZgemmStridedBatched(
        cublasHandle_t handle,
        cublasOperation_t transa, cublasOperation_t transb,
        int m, int n, int k, const cuDoubleComplex *alpha,
        const cuDoubleComplex *A, int lda, long long bsa,
        const cuDoubleComplex *B, int ldb, long long bsb,
        const cuDoubleComplex *beta,
        cuDoubleComplex *C, int ldc, long long bsc, int batchCount) {
    return mublasZgemmStridedBatched(
        handle,
        convert_mublasOperation_t(transa), convert_mublasOperation_t(transb),
        m, n, k,
        reinterpret_cast<const mublasDoubleComplex *>(alpha),
        reinterpret_cast<const mublasDoubleComplex *>(A), lda, bsa,
        reinterpret_cast<const mublasDoubleComplex *>(B), ldb, bsb,
        reinterpret_cast<const mublasDoubleComplex *>(beta),
        reinterpret_cast<mublasDoubleComplex *>(C), ldc, bsc,
        batchCount);
}

cublasStatus_t cublasStrttp(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cublasStatus_t cublasDtrttp(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cublasStatus_t cublasStpttr(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cublasStatus_t cublasDtpttr(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cublasStatus_t cublasSgetrfBatched(cublasHandle_t handle, int n, float **Aarray, int lda,
                                   int *PivotArray, int *infoArray, int batchSize) {
    return mublasSgetrfBatched(handle, n, Aarray, lda, PivotArray, infoArray, batchSize);
}

cublasStatus_t cublasDgetrfBatched(cublasHandle_t handle, int n, double **Aarray, int lda,
                                   int *PivotArray, int *infoArray, int batchSize) {
    return mublasDgetrfBatched(handle, n, Aarray, lda, PivotArray, infoArray, batchSize);
}

cublasStatus_t cublasCgetrfBatched(cublasHandle_t handle, int n, cuComplex **Aarray, int lda,
                                   int *PivotArray, int *infoArray, int batchSize) {
    return mublasCgetrfBatched(handle, n,
                                reinterpret_cast<mublasComplex** const>(Aarray), lda,
                                PivotArray, infoArray, batchSize);
}

cublasStatus_t cublasZgetrfBatched(cublasHandle_t handle, int n, cuDoubleComplex **Aarray, int lda,
                                   int *PivotArray, int *infoArray, int batchSize) {
    return mublasZgetrfBatched(handle, n,
                                reinterpret_cast<mublasDoubleComplex** const>(Aarray), lda,
                                PivotArray, infoArray, batchSize);
}

cublasStatus_t cublasSgetrsBatched(cublasHandle_t handle,
                                   cublasOperation_t trans,
                                   int n,
                                   int nrhs,
                                   const float *const Aarray[],
                                   int lda,
                                   const int *devIpiv,
                                   float *const Barray[],
                                   int ldb,
                                   int *info,
                                   int batchSize) {
    return mublasSgetrsBatched(handle,
                                convert_mublasOperation_t(trans),
                                n, nrhs,
                                const_cast<float* const*>(Aarray), lda,
                                devIpiv,
                                Barray, ldb,
                                info, batchSize);
}

cublasStatus_t cublasDgetrsBatched(cublasHandle_t handle,
                                   cublasOperation_t trans,
                                   int n,
                                   int nrhs,
                                   const double *const Aarray[],
                                   int lda,
                                   const int *devIpiv,
                                   double *const Barray[],
                                   int ldb,
                                   int *info,
                                   int batchSize) {
    return mublasDgetrsBatched(handle,
                                convert_mublasOperation_t(trans),
                                n, nrhs,
                                const_cast<double* const*>(Aarray), lda,
                                devIpiv,
                                Barray, ldb,
                                info, batchSize);
}

cublasStatus_t cublasCgetrsBatched(cublasHandle_t handle,
                                   cublasOperation_t trans,
                                   int n,
                                   int nrhs,
                                   const cuComplex *const Aarray[],
                                   int lda,
                                   const int *devIpiv,
                                   cuComplex *const Barray[],
                                   int ldb,
                                   int *info,
                                   int batchSize) {
    return mublasCgetrsBatched(handle,
                                convert_mublasOperation_t(trans),
                                n, nrhs,
                                reinterpret_cast<mublasComplex* const*>(const_cast<cuComplex* const*>(Aarray)), lda,
                                devIpiv,
                                reinterpret_cast<mublasComplex* const*>(Barray), ldb,
                                info, batchSize);
}

cublasStatus_t cublasZgetrsBatched(cublasHandle_t handle,
                                   cublasOperation_t trans,
                                   int n,
                                   int nrhs,
                                   const cuDoubleComplex** Aarray,
                                   int lda,
                                   const int *devIpiv,
                                   cuDoubleComplex** Barray,
                                   int ldb,
                                   int *info,
                                   int batchSize) {
    return mublasZgetrsBatched(handle,
                                convert_mublasOperation_t(trans),
                                n, nrhs,
                                reinterpret_cast<mublasDoubleComplex* const*>(const_cast<cuDoubleComplex* const*>(Aarray)), lda,
                                devIpiv,
                                reinterpret_cast<mublasDoubleComplex* const*>(Barray), ldb,
                                info, batchSize);
}

} // extern "C"

#endif // #ifndef INCLUDE_GUARD_MUSA_CUPY_MUBLAS_H
