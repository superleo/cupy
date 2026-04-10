#ifndef INCLUDE_GUARD_MUSA_CUPY_ROCSOLVER_H
#define INCLUDE_GUARD_MUSA_CUPY_ROCSOLVER_H

#include "cupy_musa_common.h"
#include "cupy_mublas.h"
#include <stdexcept>  // for gcc 10.0


extern "C" {
// TODO(leofang): perhaps these should be merged with the support of musaBLAS?
static mublasFillMode_t convert_mublasFill(cublasFillMode_t mode) {
    switch(static_cast<int>(mode)) {
        case 0 /* CUBLAS_FILL_MODE_LOWER */: return MUBLAS_FILL_MODE_LOWER;
        case 1 /* CUBLAS_FILL_MODE_UPPER */: return MUBLAS_FILL_MODE_UPPER;
        default: throw std::runtime_error("unrecognized mode");
    }
}

static mublasOperation_t convert_mublasOp(cublasOperation_t op) {
    return static_cast<mublasOperation_t>(static_cast<int>(op) + 111);
}

static mublasSideMode_t convert_mublasSide(cublasSideMode_t mode) {
    return static_cast<mublasSideMode_t>(static_cast<int>(mode) + 141);
}

#if MUSA_VERSION >= 309
static int convert_mublasSvect(signed char mode) {
    switch(mode) {
        case 'A': return 0 /* musolver svect all */ ;
        case 'S': return 1;
        case 'O': return 2;
        case 'N': return 3;
        default: throw std::runtime_error("unrecognized mode");
    }
}
#endif


// rocSOLVER
/* ---------- helpers ---------- */

cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t *handle) {
    return mublasCreate(handle);
}

cusolverStatus_t cusolverDnDestroy(cusolverDnHandle_t handle) {
    return mublasDestroy(handle);
}

cusolverStatus_t cusolverDnGetStream(cusolverDnHandle_t handle,
                                     cudaStream_t *streamId) {
    return mublasGetStream(handle, streamId);
}

cusolverStatus_t cusolverDnSetStream (cusolverDnHandle_t handle,
                                      cudaStream_t streamId) {
    return mublasSetStream(handle, streamId);
}

cusolverStatus_t cusolverGetProperty(libraryPropertyType type, int* val) {
    switch(type) {
        case MAJOR_VERSION: { *val = ROCSOLVER_VERSION_MAJOR; break; }
        case MINOR_VERSION: { *val = ROCSOLVER_VERSION_MINOR; break; }
        case PATCH_LEVEL:   { *val = ROCSOLVER_VERSION_PATCH; break; }
        default: throw std::runtime_error("invalid type");
    }
    return MUBLAS_STATUS_SUCCESS;
}


typedef enum cusolverDnParams_t {};

cusolverStatus_t cusolverDnCreateParams(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDestroyParams(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

/* ---------- potrf ---------- */
cusolverStatus_t cusolverDnSpotrf_bufferSize(cusolverDnHandle_t handle,
                                             cublasFillMode_t uplo,
                                             int n,
                                             float *A,
                                             int lda,
                                             int *Lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *Lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnDpotrf_bufferSize(cusolverDnHandle_t handle,
                                             cublasFillMode_t uplo,
                                             int n,
                                             double *A,
                                             int lda,
                                             int *Lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *Lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnCpotrf_bufferSize(cusolverDnHandle_t handle,
                                             cublasFillMode_t uplo,
                                             int n,
                                             cuComplex *A,
                                             int lda,
                                             int *Lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *Lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnZpotrf_bufferSize(cusolverDnHandle_t handle,
                                             cublasFillMode_t uplo,
                                             int n,
                                             cuDoubleComplex *A,
                                             int lda,
                                             int *Lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *Lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnSpotrf(cusolverDnHandle_t handle,
                                  cublasFillMode_t uplo,
                                  int n,
                                  float *A,
                                  int lda,
                                  float *Workspace,
                                  int Lwork,
                                  int *devInfo) {
    // ignore Workspace and Lwork as rocSOLVER does not need them
    return musolver_spotrf(handle, convert_mublasFill(uplo),
                            n, A, lda, devInfo);
}

cusolverStatus_t cusolverDnDpotrf(cusolverDnHandle_t handle,
                                  cublasFillMode_t uplo,
                                  int n,
                                  double *A,
                                  int lda,
                                  double *Workspace,
                                  int Lwork,
                                  int *devInfo ) {
    // ignore Workspace and Lwork as rocSOLVER does not need them
    return musolver_dpotrf(handle, convert_mublasFill(uplo),
                            n, A, lda, devInfo);
}

cusolverStatus_t cusolverDnCpotrf(cusolverDnHandle_t handle,
                                  cublasFillMode_t uplo,
                                  int n,
                                  cuComplex *A,
                                  int lda,
                                  cuComplex *Workspace,
                                  int Lwork,
                                  int *devInfo) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore Workspace and Lwork as rocSOLVER does not need them
    return musolver_cpotrf(handle, convert_mublasFill(uplo), n,
                            reinterpret_cast<musaFloatComplex*>(A), lda, devInfo);
    #endif
}

cusolverStatus_t cusolverDnZpotrf(cusolverDnHandle_t handle,
                                  cublasFillMode_t uplo,
                                  int n,
                                  cuDoubleComplex *A,
                                  int lda,
                                  cuDoubleComplex *Workspace,
                                  int Lwork,
                                  int *devInfo) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore Workspace and Lwork as rocSOLVER does not need them
    return musolver_zpotrf(handle, convert_mublasFill(uplo), n,
                            reinterpret_cast<musaDoubleComplex*>(A), lda, devInfo);
    #endif
}

cusolverStatus_t cusolverDnSpotrfBatched(cusolverDnHandle_t handle,
                                         cublasFillMode_t uplo,
                                         int n,
                                         float *Aarray[],
                                         int lda,
                                         int *infoArray,
                                         int batchSize) {
    return musolver_spotrf_batched(handle, convert_mublasFill(uplo),
                                    n, Aarray, lda, infoArray, batchSize);
}

cusolverStatus_t cusolverDnDpotrfBatched(cusolverDnHandle_t handle,
                                         cublasFillMode_t uplo,
                                         int n,
                                         double *Aarray[],
                                         int lda,
                                         int *infoArray,
                                         int batchSize) {
    return musolver_dpotrf_batched(handle, convert_mublasFill(uplo),
                                    n, Aarray, lda, infoArray, batchSize);
}

cusolverStatus_t cusolverDnCpotrfBatched(cusolverDnHandle_t handle,
                                         cublasFillMode_t uplo,
                                         int n,
                                         cuComplex *Aarray[],
                                         int lda,
                                         int *infoArray,
                                         int batchSize) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return musolver_cpotrf_batched(handle, convert_mublasFill(uplo), n,
                                    reinterpret_cast<musaFloatComplex* const*>(Aarray), lda,
                                    infoArray, batchSize);
    #endif
}

cusolverStatus_t cusolverDnZpotrfBatched(cusolverDnHandle_t handle,
                                         cublasFillMode_t uplo,
                                         int n,
                                         cuDoubleComplex *Aarray[],
                                         int lda,
                                         int *infoArray,
                                         int batchSize) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return musolver_zpotrf_batched(handle, convert_mublasFill(uplo), n,
                                    reinterpret_cast<musaDoubleComplex* const*>(Aarray), lda,
                                    infoArray, batchSize);
    #endif
}


/* ---------- getrf ---------- */
cusolverStatus_t cusolverDnSgetrf_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             float *A,
                                             int lda,
                                             int *Lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *Lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnDgetrf_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             double *A,
                                             int lda,
                                             int *Lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *Lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnCgetrf_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             cuComplex *A,
                                             int lda,
                                             int *Lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *Lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnZgetrf_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             cuDoubleComplex *A,
                                             int lda,
                                             int *Lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *Lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnSgetrf(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  float *A,
                                  int lda,
                                  float *Workspace,
                                  int *devIpiv,
                                  int *devInfo) {
    // ignore Workspace as rocSOLVER does not need it
    return musolver_sgetrf(handle, m, n, A, lda, devIpiv, devInfo);
}

cusolverStatus_t cusolverDnDgetrf(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  double *A,
                                  int lda,
                                  double *Workspace,
                                  int *devIpiv,
                                  int *devInfo) {
    // ignore Workspace as rocSOLVER does not need it
    return musolver_dgetrf(handle, m, n, A, lda, devIpiv, devInfo);
}

cusolverStatus_t cusolverDnCgetrf(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  cuComplex *A,
                                  int lda,
                                  cuComplex *Workspace,
                                  int *devIpiv,
                                  int *devInfo) {
    // ignore Workspace as rocSOLVER does not need it
    return musolver_cgetrf(handle, m, n,
                            reinterpret_cast<musaFloatComplex*>(A), lda,
                            devIpiv, devInfo);
}

cusolverStatus_t cusolverDnZgetrf(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  cuDoubleComplex *A,
                                  int lda,
                                  cuDoubleComplex *Workspace,
                                  int *devIpiv,
                                  int *devInfo) {
    // ignore Workspace as rocSOLVER does not need it
    return musolver_zgetrf(handle, m, n,
                            reinterpret_cast<musaDoubleComplex*>(A), lda,
                            devIpiv, devInfo);
}


/* ---------- getrs ---------- */
cusolverStatus_t cusolverDnSgetrs(cusolverDnHandle_t handle,
                                  cublasOperation_t trans,
                                  int n,
                                  int nrhs,
                                  const float *A,
                                  int lda,
                                  const int *devIpiv,
                                  float *B,
                                  int ldb,
                                  int *devInfo) {
    // ignore devInfo as rocSOLVER does not need it
    return musolver_sgetrs(handle,
                            convert_mublasOp(trans),
                            n, nrhs, const_cast<float*>(A), lda, devIpiv, B, ldb);
}

cusolverStatus_t cusolverDnDgetrs(cusolverDnHandle_t handle,
                                  cublasOperation_t trans,
                                  int n,
                                  int nrhs,
                                  const double *A,
                                  int lda,
                                  const int *devIpiv,
                                  double *B,
                                  int ldb,
                                  int *devInfo) {
    // ignore devInfo as rocSOLVER does not need it
    return musolver_dgetrs(handle,
                            convert_mublasOp(trans),
                            n, nrhs, const_cast<double*>(A), lda, devIpiv, B, ldb);
}

cusolverStatus_t cusolverDnCgetrs(cusolverDnHandle_t handle,
                                  cublasOperation_t trans,
                                  int n,
                                  int nrhs,
                                  const cuComplex *A,
                                  int lda,
                                  const int *devIpiv,
                                  cuComplex *B,
                                  int ldb,
                                  int *devInfo) {
    // ignore devInfo as rocSOLVER does not need it
    return musolver_cgetrs(handle,
                            convert_mublasOp(trans),
                            n, nrhs,
                            (musaFloatComplex*)(A), lda,
                            devIpiv,
                            reinterpret_cast<musaFloatComplex*>(B), ldb);
}

cusolverStatus_t cusolverDnZgetrs(cusolverDnHandle_t handle,
                                  cublasOperation_t trans,
                                  int n,
                                  int nrhs,
                                  const cuDoubleComplex *A,
                                  int lda,
                                  const int *devIpiv,
                                  cuDoubleComplex *B,
                                  int ldb,
                                  int *devInfo) {
    // ignore devInfo as rocSOLVER does not need it
    return musolver_zgetrs(handle,
                            convert_mublasOp(trans),
                            n, nrhs,
                            (musaDoubleComplex*)(A), lda,
                            devIpiv,
                            reinterpret_cast<musaDoubleComplex*>(B), ldb);
}


/* ---------- geqrf ---------- */
cusolverStatus_t cusolverDnSgeqrf_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             float *A,
                                             int lda,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnDgeqrf_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             double *A,
                                             int lda,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnCgeqrf_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             cuComplex *A,
                                             int lda,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnZgeqrf_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             cuDoubleComplex *A,
                                             int lda,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnSgeqrf(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  float *A,
                                  int lda,
                                  float *TAU,
                                  float *Workspace,
                                  int Lwork,
                                  int *devInfo) {
    // ignore Workspace, Lwork and devInfo as rocSOLVER does not need them
    return musolver_sgeqrf(handle, m, n, A, lda, TAU);
}

cusolverStatus_t cusolverDnDgeqrf(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  double *A,
                                  int lda,
                                  double *TAU,
                                  double *Workspace,
                                  int Lwork,
                                  int *devInfo) {
    // ignore Workspace, Lwork and devInfo as rocSOLVER does not need them
    return musolver_dgeqrf(handle, m, n, A, lda, TAU);
}

cusolverStatus_t cusolverDnCgeqrf(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  cuComplex *A,
                                  int lda,
                                  cuComplex *TAU,
                                  cuComplex *Workspace,
                                  int Lwork,
                                  int *devInfo) {
    // ignore Workspace, Lwork and devInfo as rocSOLVER does not need them
    return musolver_cgeqrf(handle, m, n,
                            reinterpret_cast<musaFloatComplex*>(A), lda,
                            reinterpret_cast<musaFloatComplex*>(TAU));
}

cusolverStatus_t cusolverDnZgeqrf(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  cuDoubleComplex *A,
                                  int lda,
                                  cuDoubleComplex *TAU,
                                  cuDoubleComplex *Workspace,
                                  int Lwork,
                                  int *devInfo) {
    // ignore Workspace, Lwork and devInfo as rocSOLVER does not need them
    return musolver_zgeqrf(handle, m, n,
                            reinterpret_cast<musaDoubleComplex*>(A), lda,
                            reinterpret_cast<musaDoubleComplex*>(TAU));
}


/* ---------- orgqr ---------- */
cusolverStatus_t cusolverDnSorgqr_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             int k,
                                             const float *A,
                                             int lda,
                                             const float *tau,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnDorgqr_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             int k,
                                             const double *A,
                                             int lda,
                                             const double *tau,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnSorgqr(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  int k,
                                  float *A,
                                  int lda,
                                  const float *tau,
                                  float *work,
                                  int lwork,
                                  int *info) {
    // ignore work, lwork and info as rocSOLVER does not need them
    return musolver_sorgqr(handle, m, n, k, A, lda, const_cast<float*>(tau));
}

cusolverStatus_t cusolverDnDorgqr(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  int k,
                                  double *A,
                                  int lda,
                                  const double *tau,
                                  double *work,
                                  int lwork,
                                  int *info) {
    // ignore work, lwork and info as rocSOLVER does not need them
    return musolver_dorgqr(handle, m, n, k, A, lda, const_cast<double*>(tau));
}


/* ---------- ungqr ---------- */
cusolverStatus_t cusolverDnCungqr_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             int k,
                                             const cuComplex *A,
                                             int lda,
                                             const cuComplex *tau,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnZungqr_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             int k,
                                             const cuDoubleComplex *A,
                                             int lda,
                                             const cuDoubleComplex *tau,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnCungqr(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  int k,
                                  cuComplex *A,
                                  int lda,
                                  const cuComplex *tau,
                                  cuComplex *work,
                                  int lwork,
                                  int *info) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore work, lwork and info as rocSOLVER does not need them
    return musolver_cungqr(handle, m, n, k,
                            reinterpret_cast<musaFloatComplex*>(A), lda,
                            reinterpret_cast<musaFloatComplex*>(const_cast<cuComplex*>(tau)));
    #endif
}

cusolverStatus_t cusolverDnZungqr(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  int k,
                                  cuDoubleComplex *A,
                                  int lda,
                                  const cuDoubleComplex *tau,
                                  cuDoubleComplex *work,
                                  int lwork,
                                  int *info) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore work, lwork and info as rocSOLVER does not need them
    return musolver_zungqr(handle, m, n, k,
                            reinterpret_cast<musaDoubleComplex*>(A), lda,
                            reinterpret_cast<musaDoubleComplex*>(const_cast<cuDoubleComplex*>(tau)));
    #endif
}


/* ---------- ormqr ---------- */
cusolverStatus_t cusolverDnSormqr_bufferSize(cusolverDnHandle_t handle,
                                             cublasSideMode_t side,
                                             cublasOperation_t trans,
                                             int m,
                                             int n,
                                             int k,
                                             const float *A,
                                             int lda,
                                             const float *tau,
                                             const float *C,
                                             int ldc,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnDormqr_bufferSize(cusolverDnHandle_t handle,
                                             cublasSideMode_t side,
                                             cublasOperation_t trans,
                                             int m,
                                             int n,
                                             int k,
                                             const double *A,
                                             int lda,
                                             const double *tau,
                                             const double *C,
                                             int ldc,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnSormqr(cusolverDnHandle_t handle,
                                  cublasSideMode_t side,
                                  cublasOperation_t trans,
                                  int m,
                                  int n,
                                  int k,
                                  const float *A,
                                  int lda,
                                  const float *tau,
                                  float *C,
                                  int ldc,
                                  float *work,
                                  int lwork,
                                  int *devInfo) {
    // ignore work, lwork and devInfo as rocSOLVER does not need them
    return musolver_sormqr(handle,
                            convert_mublasSide(side),
                            convert_mublasOp(trans),
                            m, n, k,
                            const_cast<float*>(A), lda,
                            const_cast<float*>(tau),
                            C, ldc);
}

cusolverStatus_t cusolverDnDormqr(cusolverDnHandle_t handle,
                                  cublasSideMode_t side,
                                  cublasOperation_t trans,
                                  int m,
                                  int n,
                                  int k,
                                  const double *A,
                                  int lda,
                                  const double *tau,
                                  double *C,
                                  int ldc,
                                  double *work,
                                  int lwork,
                                  int *devInfo) {
    // ignore work, lwork and devInfo as rocSOLVER does not need them
    return musolver_dormqr(handle,
                            convert_mublasSide(side),
                            convert_mublasOp(trans),
                            m, n, k,
                            const_cast<double*>(A), lda,
                            const_cast<double*>(tau),
                            C, ldc);
}


/* ---------- unmqr ---------- */
cusolverStatus_t cusolverDnCunmqr_bufferSize(cusolverDnHandle_t handle,
                                             cublasSideMode_t side,
                                             cublasOperation_t trans,
                                             int m,
                                             int n,
                                             int k,
                                             const cuComplex *A,
                                             int lda,
                                             const cuComplex *tau,
                                             const cuComplex *C,
                                             int ldc,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnZunmqr_bufferSize(cusolverDnHandle_t handle,
                                             cublasSideMode_t side,
                                             cublasOperation_t trans,
                                             int m,
                                             int n,
                                             int k,
                                             const cuDoubleComplex *A,
                                             int lda,
                                             const cuDoubleComplex *tau,
                                             const cuDoubleComplex *C,
                                             int ldc,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnCunmqr(cusolverDnHandle_t handle,
                                  cublasSideMode_t side,
                                  cublasOperation_t trans,
                                  int m,
                                  int n,
                                  int k,
                                  const cuComplex *A,
                                  int lda,
                                  const cuComplex *tau,
                                  cuComplex *C,
                                  int ldc,
                                  cuComplex *work,
                                  int lwork,
                                  int *devInfo) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore work, lwork and devInfo as rocSOLVER does not need them
    return musolver_cunmqr(handle, convert_mublasSide(side), convert_mublasOp(trans),
                            m, n, k, reinterpret_cast<musaFloatComplex*>(const_cast<cuComplex*>(A)),
                            lda, reinterpret_cast<musaFloatComplex*>(const_cast<cuComplex*>(tau)),
                            reinterpret_cast<musaFloatComplex*>(C), ldc);
    #endif
}

cusolverStatus_t cusolverDnZunmqr(cusolverDnHandle_t handle,
                                  cublasSideMode_t side,
                                  cublasOperation_t trans,
                                  int m,
                                  int n,
                                  int k,
                                  const cuDoubleComplex *A,
                                  int lda,
                                  const cuDoubleComplex *tau,
                                  cuDoubleComplex *C,
                                  int ldc,
                                  cuDoubleComplex *work,
                                  int lwork,
                                  int *devInfo) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore work, lwork and devInfo as rocSOLVER does not need them
    return musolver_zunmqr(handle, convert_mublasSide(side), convert_mublasOp(trans),
                            m, n, k, reinterpret_cast<musaDoubleComplex*>(const_cast<cuDoubleComplex*>(A)),
                            lda, reinterpret_cast<musaDoubleComplex*>(const_cast<cuDoubleComplex*>(tau)),
                            reinterpret_cast<musaDoubleComplex*>(C), ldc);
    #endif
}


/* ---------- gesvd ---------- */
cusolverStatus_t cusolverDnSgesvd_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnDgesvd_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnCgesvd_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnZgesvd_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             int *lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnSgesvd(cusolverDnHandle_t handle,
                                  signed char jobu,
                                  signed char jobvt,
                                  int m,
                                  int n,
                                  float *A,
                                  int lda,
                                  float *S,
                                  float *U,
                                  int ldu,
                                  float *VT,
                                  int ldvt,
                                  float *work,
                                  int lwork,
                                  float *rwork,
                                  int *info) {
    #if MUSA_VERSION < 309
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore work and lwork as rocSOLVER does not need them
    return musolver_sgesvd(handle, convert_mublasSvect(jobu), convert_mublasSvect(jobvt),
                            m, n, A, lda, S, U, ldu, VT, ldvt, rwork, mublas_outofplace,  // always out-of-place
                            info);
    #endif
}

cusolverStatus_t cusolverDnDgesvd(cusolverDnHandle_t handle,
                                  signed char jobu,
                                  signed char jobvt,
                                  int m,
                                  int n,
                                  double *A,
                                  int lda,
                                  double *S,
                                  double *U,
                                  int ldu,
                                  double *VT,
                                  int ldvt,
                                  double *work,
                                  int lwork,
                                  double *rwork,
                                  int *info) {
    #if MUSA_VERSION < 309
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore work and lwork as rocSOLVER does not need them
    return musolver_dgesvd(handle, convert_mublasSvect(jobu), convert_mublasSvect(jobvt),
                            m, n, A, lda, S, U, ldu, VT, ldvt, rwork, mublas_outofplace,  // always out-of-place
                            info);
    #endif
}

cusolverStatus_t cusolverDnCgesvd(cusolverDnHandle_t handle,
                                  signed char jobu,
                                  signed char jobvt,
                                  int m,
                                  int n,
                                  cuComplex *A,
                                  int lda,
                                  float *S,
                                  cuComplex *U,
                                  int ldu,
                                  cuComplex *VT,
                                  int ldvt,
                                  cuComplex *work,
                                  int lwork,
                                  float *rwork,
                                  int *info) {
    #if MUSA_VERSION < 309
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore work and lwork as rocSOLVER does not need them
    return musolver_cgesvd(handle, convert_mublasSvect(jobu), convert_mublasSvect(jobvt),
                            m, n, reinterpret_cast<musaFloatComplex*>(A), lda,
                            S, reinterpret_cast<musaFloatComplex*>(U), ldu,
                            reinterpret_cast<musaFloatComplex*>(VT), ldvt, rwork,
                            mublas_outofplace,  // always out-of-place
                            info);
    #endif
}

cusolverStatus_t cusolverDnZgesvd(cusolverDnHandle_t handle,
                                  signed char jobu,
                                  signed char jobvt,
                                  int m,
                                  int n,
                                  cuDoubleComplex *A,
                                  int lda,
                                  double *S,
                                  cuDoubleComplex *U,
                                  int ldu,
                                  cuDoubleComplex *VT,
                                  int ldvt,
                                  cuDoubleComplex *work,
                                  int lwork,
                                  double *rwork,
                                  int *info) {
    #if MUSA_VERSION < 309
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore work and lwork as rocSOLVER does not need them
    return musolver_zgesvd(handle, convert_mublasSvect(jobu), convert_mublasSvect(jobvt),
                            m, n, reinterpret_cast<musaDoubleComplex*>(A), lda,
                            S, reinterpret_cast<musaDoubleComplex*>(U), ldu,
                            reinterpret_cast<musaDoubleComplex*>(VT), ldvt, rwork,
                            mublas_outofplace,  // always out-of-place
                            info);
    #endif
}


/* ---------- batched gesvd ---------- */
// Because rocSOLVER provides no counterpart for gesvdjBatched, we wrap its batched version directly.
typedef enum {
    CUSOLVER_EIG_MODE_NOVECTOR=0,
    CUSOLVER_EIG_MODE_VECTOR=1
} cusolverEigMode_t;
typedef void* gesvdjInfo_t;

cusolverStatus_t cusolverDnCreateGesvdjInfo(...) {
    // should always success as rocSOLVER does not need it
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnDestroyGesvdjInfo(...) {
    // should always success as rocSOLVER does not need it
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnSgesvdjBatched_bufferSize(
        cusolverDnHandle_t handle,
        cusolverEigMode_t jobz,
        int m,
        int n,
        const float *A,
        int lda,
        const float *S,
        const float *U,
        int ldu,
        const float *V,
        int ldv,
        int *lwork,
        gesvdjInfo_t params,
        int batchSize) {
    // rocSOLVER does not need extra workspace, but it needs to allocate memory for storing
    // the bidiagonal matrix B associated with A, which we don't need, so we use this workspace
    // to store it
    *lwork = batchSize * (m<n?m:n);  // note: counts, not bytes!
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnDgesvdjBatched_bufferSize(
        cusolverDnHandle_t handle,
        cusolverEigMode_t jobz,
        int m,
        int n,
        const double *A,
        int lda,
        const double *S,
        const double *U,
        int ldu,
        const double *V,
        int ldv,
        int *lwork,
        gesvdjInfo_t params,
        int batchSize) {
    // rocSOLVER does not need extra workspace, but it needs to allocate memory for storing
    // the bidiagonal matrix B associated with A, which we don't need, so we use this workspace
    // to store it
    *lwork = batchSize * (m<n?m:n);  // note: counts, not bytes!
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnCgesvdjBatched_bufferSize(
        cusolverDnHandle_t handle,
        cusolverEigMode_t jobz,
        int m,
        int n,
        const cuComplex *A,
        int lda,
        const float *S,
        const cuComplex *U,
        int ldu,
        const cuComplex *V,
        int ldv,
        int *lwork,
        gesvdjInfo_t params,
        int batchSize) {
    // rocSOLVER does not need extra workspace, but it needs to allocate memory for storing
    // the bidiagonal matrix B associated with A, which we don't need, so we use this workspace
    // to store it
    *lwork = batchSize * (m<n?m:n);  // note: counts, not bytes!
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnZgesvdjBatched_bufferSize(
        cusolverDnHandle_t handle,
        cusolverEigMode_t jobz,
        int m,
        int n,
        const cuDoubleComplex *A,
        int lda,
        const double *S,
        const cuDoubleComplex *U,
        int ldu,
        const cuDoubleComplex *V,
        int ldv,
        int *lwork,
        gesvdjInfo_t params,
        int batchSize) {
    // rocSOLVER does not need extra workspace, but it needs to allocate memory for storing
    // the bidiagonal matrix B associated with A, which we don't need, so we use this workspace
    // to store it
    *lwork = batchSize * (m<n?m:n);  // note: counts, not bytes!
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnSgesvdjBatched(
        cusolverDnHandle_t handle,
        cusolverEigMode_t jobz,
        int m,
        int n,
        float *A,
        int lda,
        float *S,
        float *U,
        int ldu,
        float *V,
        int ldv,
        float *work,
        int lwork,
        int *info,
        gesvdjInfo_t params,
        int batchSize) {
    #if MUSA_VERSION < 309
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    mublas_svect leftv, rightv;
    mublas_stride stU, stV;
    if (jobz == CUSOLVER_EIG_MODE_NOVECTOR) {
        leftv = mublas_svect_none;
        rightv = mublas_svect_none;
        stU = ldu * (m<n?m:n);
        stV = ldv * n;
    } else {  // CUSOLVER_EIG_MODE_VECTOR
        leftv = mublas_svect_all;
        rightv = mublas_svect_all;
        stU = ldu * m;
        stV = ldv * n;
    }
    return musolver_sgesvd_batched(handle, leftv, rightv,
                                    m, n, reinterpret_cast<float* const*>(A), lda,
                                    S, m<n?m:n,
                                    U, ldu, stU,
                                    V, ldv, stV,
                                    // since we can't pass in another array through the API, and work is unused,
                                    // we use it to store the temporary E array, to be discarded after calculation
                                    work, (m<n?m:n)-1,
                                    mublas_outofplace, // always out-of-place
                                    info, batchSize);
    #endif
}

cusolverStatus_t cusolverDnDgesvdjBatched(
        cusolverDnHandle_t handle,
        cusolverEigMode_t jobz,
        int m,
        int n,
        double *A,
        int lda,
        double *S,
        double *U,
        int ldu,
        double *V,
        int ldv,
        double *work,
        int lwork,
        int *info,
        gesvdjInfo_t params,
        int batchSize) {
    #if MUSA_VERSION < 309
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    mublas_svect leftv, rightv;
    mublas_stride stU, stV;
    if (jobz == CUSOLVER_EIG_MODE_NOVECTOR) {
        leftv = mublas_svect_none;
        rightv = mublas_svect_none;
        stU = ldu * (m<n?m:n);
        stV = ldv * n;
    } else {  // CUSOLVER_EIG_MODE_VECTOR
        leftv = mublas_svect_all;
        rightv = mublas_svect_all;
        stU = ldu * m;
        stV = ldv * n;
    }
    return musolver_dgesvd_batched(handle, leftv, rightv,
                                    m, n, reinterpret_cast<double* const*>(A), lda,
                                    S, m<n?m:n,
                                    U, ldu, stU,
                                    V, ldv, stV,
                                    // since we can't pass in another array through the API, and work is unused,
                                    // we use it to store the temporary E array, to be discarded after calculation
                                    work, (m<n?m:n)-1,
                                    mublas_outofplace, // always out-of-place
                                    info, batchSize);
    #endif
}

cusolverStatus_t cusolverDnCgesvdjBatched(
        cusolverDnHandle_t handle,
        cusolverEigMode_t jobz,
        int m,
        int n,
        cuComplex *A,
        int lda,
        float *S,
        cuComplex *U,
        int ldu,
        cuComplex *V,
        int ldv,
        cuComplex *work,
        int lwork,
        int *info,
        gesvdjInfo_t params,
        int batchSize) {
    #if MUSA_VERSION < 309
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    mublas_svect leftv, rightv;
    mublas_stride stU, stV;
    if (jobz == CUSOLVER_EIG_MODE_NOVECTOR) {
        leftv = mublas_svect_none;
        rightv = mublas_svect_none;
        stU = ldu * (m<n?m:n);
        stV = ldv * n;
    } else {  // CUSOLVER_EIG_MODE_VECTOR
        leftv = mublas_svect_all;
        rightv = mublas_svect_all;
        stU = ldu * m;
        stV = ldv * n;
    }
    return musolver_cgesvd_batched(handle, leftv, rightv,
                                    m, n, reinterpret_cast<musaFloatComplex* const*>(A), lda,
                                    S, m<n?m:n,
                                    reinterpret_cast<musaFloatComplex*>(U), ldu, stU,
                                    reinterpret_cast<musaFloatComplex*>(V), ldv, stV,
                                    // since we can't pass in another array through the API, and work is unused,
                                    // we use it to store the temporary E array, to be discarded after calculation
                                    reinterpret_cast<float*>(work), (m<n?m:n)-1,
                                    mublas_outofplace, // always out-of-place
                                    info, batchSize);
    #endif
}

cusolverStatus_t cusolverDnZgesvdjBatched(
        cusolverDnHandle_t handle,
        cusolverEigMode_t jobz,
        int m,
        int n,
        cuDoubleComplex *A,
        int lda,
        double *S,
        cuDoubleComplex *U,
        int ldu,
        cuDoubleComplex *V,
        int ldv,
        cuDoubleComplex *work,
        int lwork,
        int *info,
        gesvdjInfo_t params,
        int batchSize) {
    #if MUSA_VERSION < 309
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    mublas_svect leftv, rightv;
    mublas_stride stU, stV;
    if (jobz == CUSOLVER_EIG_MODE_NOVECTOR) {
        leftv = mublas_svect_none;
        rightv = mublas_svect_none;
        stU = ldu * (m<n?m:n);
        stV = ldv * n;
    } else {  // CUSOLVER_EIG_MODE_VECTOR
        leftv = mublas_svect_all;
        rightv = mublas_svect_all;
        stU = ldu * m;
        stV = ldv * n;
    }
    return musolver_zgesvd_batched(handle, leftv, rightv,
                                    m, n, reinterpret_cast<musaDoubleComplex* const*>(A), lda,
                                    S, m<n?m:n,
                                    reinterpret_cast<musaDoubleComplex*>(U), ldu, stU,
                                    reinterpret_cast<musaDoubleComplex*>(V), ldv, stV,
                                    // since we can't pass in another array through the API, and work is unused,
                                    // we use it to store the temporary E array, to be discarded after calculation
                                    reinterpret_cast<double*>(work), (m<n?m:n)-1,
                                    mublas_outofplace, // always out-of-place
                                    info, batchSize);
    #endif
}


/* ---------- gebrd ---------- */
cusolverStatus_t cusolverDnSgebrd_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             int *Lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *Lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnDgebrd_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             int *Lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *Lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnCgebrd_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             int *Lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *Lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnZgebrd_bufferSize(cusolverDnHandle_t handle,
                                             int m,
                                             int n,
                                             int *Lwork) {
    // this needs to return 0 because rocSolver does not rely on it
    *Lwork = 0;
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnSgebrd(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  float *A,
                                  int lda,
                                  float *D,
                                  float *E,
                                  float *TAUQ,
                                  float *TAUP,
                                  float *Work,
                                  int Lwork,
                                  int *devInfo) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore work, lwork and devinfo as rocSOLVER does not need them
    return musolver_sgebrd(handle, m, n, A, lda, D, E, TAUQ, TAUP);
    #endif
}

cusolverStatus_t cusolverDnDgebrd(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  double *A,
                                  int lda,
                                  double *D,
                                  double *E,
                                  double *TAUQ,
                                  double *TAUP,
                                  double *Work,
                                  int Lwork,
                                  int *devInfo) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore work, lwork and devinfo as rocSOLVER does not need them
    return musolver_dgebrd(handle, m, n, A, lda, D, E, TAUQ, TAUP);
    #endif
}

cusolverStatus_t cusolverDnCgebrd(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  cuComplex *A,
                                  int lda,
                                  float *D,
                                  float *E,
                                  cuComplex *TAUQ,
                                  cuComplex *TAUP,
                                  cuComplex *Work,
                                  int Lwork,
                                  int *devInfo) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore work, lwork and devinfo as rocSOLVER does not need them
    return musolver_cgebrd(handle, m, n, reinterpret_cast<musaFloatComplex*>(A),
                            lda, D, E, reinterpret_cast<musaFloatComplex*>(TAUQ),
                            reinterpret_cast<musaFloatComplex*>(TAUP));
    #endif
}

cusolverStatus_t cusolverDnZgebrd(cusolverDnHandle_t handle,
                                  int m,
                                  int n,
                                  cuDoubleComplex *A,
                                  int lda,
                                  double *D,
                                  double *E,
                                  cuDoubleComplex *TAUQ,
                                  cuDoubleComplex *TAUP,
                                  cuDoubleComplex *Work,
                                  int Lwork,
                                  int *devInfo) {
    #if MUSA_VERSION < 306
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    // ignore work, lwork and devinfo as rocSOLVER does not need them
    return musolver_zgebrd(handle, m, n, reinterpret_cast<musaDoubleComplex*>(A),
                            lda, D, E, reinterpret_cast<musaDoubleComplex*>(TAUQ),
                            reinterpret_cast<musaDoubleComplex*>(TAUP));
    #endif
}


/* ---------- syevj ---------- */
typedef void* syevjInfo_t;

#if MUSA_VERSION >= 402
static int convert_mublasEvect(cusolverEigMode_t mode) {
    switch(mode) {
        // as of MUSA 4.2.0 mublas_evect_tridiagonal is not supported
        case 0 /* CUSOLVER_EIG_MODE_NOVECTOR */: return 0;
        case 1 /* CUSOLVER_EIG_MODE_VECTOR */  : return 1;
        default: throw std::runtime_error("unrecognized mode");
    }
}
#endif

cusolverStatus_t cusolverDnCreateSyevjInfo(syevjInfo_t *info) {
    // TODO(leofang): set info to NULL? We don't use it anyway...
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnDestroySyevjInfo(syevjInfo_t info) {
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnSsyevj_bufferSize(cusolverDnHandle_t handle,
                                             cusolverEigMode_t jobz,
                                             cublasFillMode_t uplo,
                                             int n,
                                             const float *A,
                                             int lda,
                                             const float *W,
                                             int *lwork,
                                             syevjInfo_t params) {
    // rocSOLVER does not need extra workspace, but it needs to allocate memory for storing
    // the tridiagonal matrix T associated with A, which we don't need, so we use this workspace
    // to store it
    *lwork = n;  // note: counts, not bytes!
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnDsyevj_bufferSize(cusolverDnHandle_t handle,
                                             cusolverEigMode_t jobz,
                                             cublasFillMode_t uplo,
                                             int n,
                                             const double *A,
                                             int lda,
                                             const double *W,
                                             int *lwork,
                                             syevjInfo_t params) {
    // rocSOLVER does not need extra workspace, but it needs to allocate memory for storing
    // the tridiagonal matrix T associated with A, which we don't need, so we use this workspace
    // to store it
    *lwork = n;  // note: counts, not bytes!
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnCheevj_bufferSize(cusolverDnHandle_t handle,
                                             cusolverEigMode_t jobz,
                                             cublasFillMode_t uplo,
                                             int n,
                                             const cuComplex *A,
                                             int lda,
                                             const float *W,
                                             int *lwork,
                                             syevjInfo_t params) {
    // rocSOLVER does not need extra workspace, but it needs to allocate memory for storing
    // the tridiagonal matrix T associated with A, which we don't need, so we use this workspace
    // to store it
    *lwork = n;  // note: counts, not bytes!
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnZheevj_bufferSize(cusolverDnHandle_t handle,
                                             cusolverEigMode_t jobz,
                                             cublasFillMode_t uplo,
                                             int n,
                                             const cuDoubleComplex *A,
                                             int lda,
                                             const double *W,
                                             int *lwork,
                                             syevjInfo_t params) {
    // rocSOLVER does not need extra workspace, but it needs to allocate memory for storing
    // the tridiagonal matrix T associated with A, which we don't need, so we use this workspace
    // to store it
    *lwork = n;  // note: counts, not bytes!
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnSsyevj(cusolverDnHandle_t handle,
                                  cusolverEigMode_t jobz,
                                  cublasFillMode_t uplo,
                                  int n,
                                  float *A,
                                  int lda,
                                  float *W,
                                  float *work,
                                  int lwork,
                                  int *info,
                                  syevjInfo_t params) {
    #if MUSA_VERSION < 402
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return musolver_ssyev(handle, convert_mublasEvect(jobz), convert_mublasFill(uplo),
                           n, A, lda, W,
                           // since we can't pass in another array through the API, and work is unused,
                           // we use it to store the temporary E array, to be discarded after calculation
                           work,
                           info);
    #endif
}

cusolverStatus_t cusolverDnDsyevj(cusolverDnHandle_t handle,
                                  cusolverEigMode_t jobz,
                                  cublasFillMode_t uplo,
                                  int n,
                                  double *A,
                                  int lda,
                                  double *W,
                                  double *work,
                                  int lwork,
                                  int *info,
                                  syevjInfo_t params) {
    #if MUSA_VERSION < 402
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return musolver_dsyev(handle, convert_mublasEvect(jobz), convert_mublasFill(uplo),
                           n, A, lda, W,
                           // since we can't pass in another array through the API, and work is unused,
                           // we use it to store the temporary E array, to be discarded after calculation
                           work,
                           info);
    #endif
}

cusolverStatus_t cusolverDnCheevj(cusolverDnHandle_t handle,
                                  cusolverEigMode_t jobz,
                                  cublasFillMode_t uplo,
                                  int n,
                                  cuComplex *A,
                                  int lda,
                                  float *W,
                                  cuComplex *work,
                                  int lwork,
                                  int *info,
                                  syevjInfo_t params) {
    #if MUSA_VERSION < 402
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return musolver_cheev(handle, convert_mublasEvect(jobz), convert_mublasFill(uplo),
                           n, reinterpret_cast<musaFloatComplex*>(A), lda, W,
                           // since we can't pass in another array through the API, and work is unused,
                           // we use it to store the temporary E array, to be discarded after calculation
                           reinterpret_cast<float*>(work),
                           info);
    #endif
}

cusolverStatus_t cusolverDnZheevj(cusolverDnHandle_t handle,
                                  cusolverEigMode_t jobz,
                                  cublasFillMode_t uplo,
                                  int n,
                                  cuDoubleComplex *A,
                                  int lda,
                                  double *W,
                                  cuDoubleComplex *work,
                                  int lwork,
                                  int *info,
                                  syevjInfo_t params) {
    #if MUSA_VERSION < 402
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return musolver_zheev(handle, convert_mublasEvect(jobz), convert_mublasFill(uplo),
                           n, reinterpret_cast<musaDoubleComplex*>(A), lda, W,
                           // since we can't pass in another array through the API, and work is unused,
                           // we use it to store the temporary E array, to be discarded after calculation
                           reinterpret_cast<double*>(work),
                           info);
    #endif
}

/* ---------- batched syevj ---------- */
cusolverStatus_t cusolverDnSsyevjBatched_bufferSize(cusolverDnHandle_t handle,
                                                    cusolverEigMode_t jobz,
                                                    cublasFillMode_t uplo,
                                                    int n,
                                                    const float *A,
                                                    int lda,
                                                    const float *W,
                                                    int *lwork,
                                                    syevjInfo_t params,
                                                    int batchSize) {
    // rocSOLVER does not need extra workspace, but it needs to allocate memory for storing
    // the tridiagonal matrix T associated with A, which we don't need, so we use this workspace
    // to store it
    *lwork = batchSize * n;  // note: counts, not bytes!
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnDsyevjBatched_bufferSize(cusolverDnHandle_t handle,
                                                    cusolverEigMode_t jobz,
                                                    cublasFillMode_t uplo,
                                                    int n,
                                                    const double *A,
                                                    int lda,
                                                    const double *W,
                                                    int *lwork,
                                                    syevjInfo_t params,
                                                    int batchSize) {
    // rocSOLVER does not need extra workspace, but it needs to allocate memory for storing
    // the tridiagonal matrix T associated with A, which we don't need, so we use this workspace
    // to store it
    *lwork = batchSize * n;  // note: counts, not bytes!
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnCheevjBatched_bufferSize(cusolverDnHandle_t handle,
                                                    cusolverEigMode_t jobz,
                                                    cublasFillMode_t uplo,
                                                    int n,
                                                    const cuComplex *A,
                                                    int lda,
                                                    const float *W,
                                                    int *lwork,
                                                    syevjInfo_t params,
                                                    int batchSize) {
    // rocSOLVER does not need extra workspace, but it needs to allocate memory for storing
    // the tridiagonal matrix T associated with A, which we don't need, so we use this workspace
    // to store it
    *lwork = batchSize * n;  // note: counts, not bytes!
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnZheevjBatched_bufferSize(cusolverDnHandle_t handle,
                                                    cusolverEigMode_t jobz,
                                                    cublasFillMode_t uplo,
                                                    int n,
                                                    const cuDoubleComplex *A,
                                                    int lda,
                                                    const double *W,
                                                    int *lwork,
                                                    syevjInfo_t params,
                                                    int batchSize) {
    // rocSOLVER does not need extra workspace, but it needs to allocate memory for storing
    // the tridiagonal matrix T associated with A, which we don't need, so we use this workspace
    // to store it
    *lwork = batchSize * n;  // note: counts, not bytes!
    return MUBLAS_STATUS_SUCCESS;
}

cusolverStatus_t cusolverDnSsyevjBatched(cusolverDnHandle_t handle,
                                         cusolverEigMode_t jobz,
                                         cublasFillMode_t uplo,
                                         int n,
                                         float *A,
                                         int lda,
                                         float *W,
                                         float *work,
                                         int lwork,
                                         int *info,
                                         syevjInfo_t params,
                                         int batchSize) {
    #if MUSA_VERSION < 402
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return musolver_ssyev_batched(handle, convert_mublasEvect(jobz), convert_mublasFill(uplo),
                                   n, reinterpret_cast<float* const*>(A), lda, W, n,
                                   // since we can't pass in another array through the API, and work is unused,
                                   // we use it to store the temporary E array, to be discarded after calculation
                                   work, n,
                                   info, batchSize);
    #endif
}

cusolverStatus_t cusolverDnDsyevjBatched(cusolverDnHandle_t handle,
                                         cusolverEigMode_t jobz,
                                         cublasFillMode_t uplo,
                                         int n,
                                         double *A,
                                         int lda,
                                         double *W,
                                         double *work,
                                         int lwork,
                                         int *info,
                                         syevjInfo_t params,
                                         int batchSize) {
    #if MUSA_VERSION < 402
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return musolver_dsyev_batched(handle, convert_mublasEvect(jobz), convert_mublasFill(uplo),
                                   n, reinterpret_cast<double* const*>(A), lda, W, n,
                                   // since we can't pass in another array through the API, and work is unused,
                                   // we use it to store the temporary E array, to be discarded after calculation
                                   work, n,
                                   info, batchSize);
    #endif
}

cusolverStatus_t cusolverDnCheevjBatched(cusolverDnHandle_t handle,
                                         cusolverEigMode_t jobz,
                                         cublasFillMode_t uplo,
                                         int n,
                                         cuComplex *A,
                                         int lda,
                                         float *W,
                                         cuComplex *work,
                                         int lwork,
                                         int *info,
                                         syevjInfo_t params,
                                         int batchSize) {
    #if MUSA_VERSION < 402
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return musolver_cheev_batched(handle, convert_mublasEvect(jobz), convert_mublasFill(uplo),
                                   n, reinterpret_cast<musaFloatComplex* const*>(A), lda, W, n,
                                   // since we can't pass in another array through the API, and work is unused,
                                   // we use it to store the temporary E array, to be discarded after calculation
                                   reinterpret_cast<float*>(work), n,
                                   info, batchSize);
    #endif
}

cusolverStatus_t cusolverDnZheevjBatched(cusolverDnHandle_t handle,
                                         cusolverEigMode_t jobz,
                                         cublasFillMode_t uplo,
                                         int n,
                                         cuDoubleComplex *A,
                                         int lda,
                                         double *W,
                                         cuDoubleComplex *work,
                                         int lwork,
                                         int *info,
                                         syevjInfo_t params,
                                         int batchSize) {
    #if MUSA_VERSION < 402
    return MUBLAS_STATUS_NOT_SUPPORTED;
    #else
    return musolver_zheev_batched(handle, convert_mublasEvect(jobz), convert_mublasFill(uplo),
                                   n, reinterpret_cast<musaDoubleComplex* const*>(A), lda, W, n,
                                   // since we can't pass in another array through the API, and work is unused,
                                   // we use it to store the temporary E array, to be discarded after calculation
                                   reinterpret_cast<double*>(work), n,
                                   info, batchSize);
    #endif
}


/* all of the stubs below are unsupported functions; the supported ones are moved to above */

typedef enum{} cusolverEigType_t;
typedef void* cusolverSpHandle_t;
typedef void* cusparseMatDescr_t;

cusolverStatus_t cusolverSpGetStream(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpSetStream(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}


/* ---------- potrs ---------- */
cusolverStatus_t cusolverDnSpotrs(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnDpotrs(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnCpotrs(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnZpotrs(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnSpotrsBatched(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnDpotrsBatched(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnCpotrsBatched(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnZpotrsBatched(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}


/* ---------- sytrf ---------- */
cusolverStatus_t cusolverDnSsytrf_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnDsytrf_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnCsytrf_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnZsytrf_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnSsytrf(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnDsytrf(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnCsytrf(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnZsytrf(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnXgesvdjSetTolerance(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnXgesvdjSetMaxSweeps(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnXgesvdjSetSortEig(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnXgesvdjGetResidual(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnXgesvdjGetSweeps(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnSgesvdj_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnDgesvdj_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnCgesvdj_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnZgesvdj_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnSgesvdj(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnDgesvdj(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnCgesvdj(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnZgesvdj(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}


cusolverStatus_t cusolverDnSgesvdaStridedBatched_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnDgesvdaStridedBatched_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnCgesvdaStridedBatched_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnZgesvdaStridedBatched_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnSgesvdaStridedBatched(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnDgesvdaStridedBatched(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnCgesvdaStridedBatched(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnZgesvdaStridedBatched(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnZZgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZCgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZYgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZKgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnCCgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnCYgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnCKgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDDgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDSgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDXgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDHgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnSSgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnSXgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnSHgels_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZZgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZCgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZYgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZKgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnCCgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnCYgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnCKgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDDgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDSgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDXgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDHgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnSSgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnSXgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnSHgels(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnSsyevd_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnDsyevd_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnCheevd_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnZheevd_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnSsyevd(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnDsyevd(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnCheevd(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnZheevd(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnXsyevjSetTolerance(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnXsyevjSetMaxSweeps(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnXsyevjSetSortEig(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnXsyevjGetResidual(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnXsyevjGetSweeps(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnZZgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZCgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZYgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZKgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnCCgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnCYgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnCKgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDDgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDSgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDXgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDHgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnSSgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnSXgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnSHgesv_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZZgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZCgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZYgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnZKgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnCCgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnCYgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnCKgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDDgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDSgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDXgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnDHgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnSSgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnSXgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnSHgesv(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnXsyevd_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnXsyevd(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverDnXgeev_bufferSize(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}
cusolverStatus_t cusolverDnXgeev(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpCreate(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpDestroy(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpScsrlsvqr(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpDcsrlsvqr(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpCcsrlsvqr(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpZcsrlsvqr(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpScsrlsvchol(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpDcsrlsvchol(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpCcsrlsvchol(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpZcsrlsvchol(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpScsreigvsi(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpDcsreigvsi(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpCcsreigvsi(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

cusolverStatus_t cusolverSpZcsreigvsi(...) {
    return MUBLAS_STATUS_NOT_SUPPORTED;
}

} // extern "C"

#endif // #ifdef INCLUDE_GUARD_MUSA_CUPY_ROCSOLVER_H
