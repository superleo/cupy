

#ifndef INCLUDE_GUARD_MUSA_CUPY_MUSASPARSE_H
#define INCLUDE_GUARD_MUSA_CUPY_MUSASPARSE_H
#include <musparse.h>
#include <musa_version.h>    // for MUSA_VERSION
#include <musa/library_types.h>  // for musaDataType
#include <stdexcept>  // for gcc 10.0

#if MUSA_VERSION >= 402
static musaDataType convert_hipDatatype(cudaDataType type) {
    switch(static_cast<int>(type)) {
        case 2 /* CUDA_R_16F */: return MUSA_R_16F;
        case 0 /* CUDA_R_32F */: return MUSA_R_32F;
        case 1 /* CUDA_R_64F */: return MUSA_R_64F;
        case 6 /* CUDA_C_16F */: return MUSA_C_16F;
        case 4 /* CUDA_C_32F */: return MUSA_C_32F;
        case 5 /* CUDA_C_64F */: return MUSA_C_64F;
        default: throw std::runtime_error("unrecognized type");
    }
}
#endif


#if MUSA_VERSION < 401
#define MUSASPARSE_STATUS_NOT_SUPPORTED (musasparseStatus_t)10
#endif


extern "C" {

typedef musasparseIndexBase_t cusparseIndexBase_t;
typedef musasparseStatus_t cusparseStatus_t;

typedef musasparseHandle_t cusparseHandle_t;
typedef musasparseMatDescr_t cusparseMatDescr_t;
#if MUSA_VERSION < 308
typedef void* bsric02Info_t;
#endif

#if MUSA_VERSION < 309
typedef void* bsrilu02Info_t;
#endif


typedef musasparseMatrixType_t cusparseMatrixType_t;
typedef musasparseFillMode_t cusparseFillMode_t;
typedef musasparseDiagType_t cusparseDiagType_t;
typedef musasparseOperation_t cusparseOperation_t;
typedef musasparsePointerMode_t cusparsePointerMode_t;
typedef musasparseAction_t cusparseAction_t;
typedef musasparseDirection_t cusparseDirection_t;
typedef enum {} cusparseAlgMode_t;
typedef musasparseSolvePolicy_t cusparseSolvePolicy_t;

// Version
cusparseStatus_t cusparseGetVersion(cusparseHandle_t handle,
                                    int*             version) {
  return musasparseGetVersion(handle, version);
}

// Error handling
const char* cusparseGetErrorName(...) {
    // Unavailable in musaSparse; this should not be called
    return "CUPY_MUSASPARSE_BINDING_UNEXPECTED_ERROR";
}

const char* cusparseGetErrorString(...) {
    // Unavailable in musaSparse; this should not be called
    return "unexpected error in CuPy musaSparse binding";
}

// cuSPARSE Helper Function
cusparseStatus_t cusparseCreate(cusparseHandle_t* handle) {
  return musasparseCreate(handle);
}

cusparseStatus_t cusparseCreateMatDescr(cusparseMatDescr_t* descrA) {
  return musasparseCreateMatDescr(descrA);
}

cusparseStatus_t cusparseDestroy(cusparseHandle_t handle) {
  return musasparseDestroy(handle);
}

cusparseStatus_t cusparseDestroyMatDescr(cusparseMatDescr_t descrA) {
  return musasparseDestroyMatDescr(descrA);
}

cusparseStatus_t cusparseSetMatIndexBase(cusparseMatDescr_t  descrA,
                                         cusparseIndexBase_t base) {
  return musasparseSetMatIndexBase(descrA, base);
}

cusparseStatus_t cusparseSetMatType(cusparseMatDescr_t   descrA,
                                    cusparseMatrixType_t type) {
  return musasparseSetMatType(descrA, type);
}

cusparseStatus_t cusparseSetMatFillMode(cusparseMatDescr_t descrA,
                                        cusparseFillMode_t fillMode) {
  return musasparseSetMatFillMode(descrA, fillMode);
}

cusparseStatus_t cusparseSetMatDiagType(cusparseMatDescr_t descrA,
                                        cusparseDiagType_t diagType) {
  return musasparseSetMatDiagType(descrA, diagType);
}

cusparseStatus_t cusparseSetPointerMode(cusparseHandle_t      handle,
                                        cusparsePointerMode_t mode) {
  return musasparseSetPointerMode(handle, mode);
}

// Stream
cusparseStatus_t cusparseSetStream(cusparseHandle_t handle,
                                   cudaStream_t     streamId) {
  return musasparseSetStream(handle, streamId);
}

cusparseStatus_t cusparseGetStream(cusparseHandle_t handle,
                                   cudaStream_t*    streamId) {
  return musasparseGetStream(handle, streamId);
}

// cuSPARSE Level1 Function
cusparseStatus_t cusparseSgthr(cusparseHandle_t    handle,
                               int                 nnz,
                               const float*        y,
                               float*              xVal,
                               const int*          xInd,
                               cusparseIndexBase_t idxBase) {
  return musasparseSgthr(handle, nnz, y, xVal, xInd, idxBase);
}

cusparseStatus_t cusparseDgthr(cusparseHandle_t    handle,
                               int                 nnz,
                               const double*       y,
                               double*             xVal,
                               const int*          xInd,
                               cusparseIndexBase_t idxBase) {
  return musasparseDgthr(handle, nnz, y, xVal, xInd, idxBase);
}

cusparseStatus_t cusparseCgthr(cusparseHandle_t    handle,
                               int                 nnz,
                               const cuComplex*    y,
                               cuComplex*          xVal,
                               const int*          xInd,
                               cusparseIndexBase_t idxBase) {
  return musasparseCgthr(handle, nnz, reinterpret_cast<const musaComplex*>(y), reinterpret_cast<musaComplex*>(xVal), xInd, idxBase);
}

cusparseStatus_t cusparseZgthr(cusparseHandle_t       handle,
                               int                    nnz,
                               const cuDoubleComplex* y,
                               cuDoubleComplex*       xVal,
                               const int*             xInd,
                               cusparseIndexBase_t    idxBase) {
  return musasparseZgthr(handle, nnz, reinterpret_cast<const musaDoubleComplex*>(y), reinterpret_cast<musaDoubleComplex*>(xVal), xInd, idxBase);
}

// cuSPARSE Level2 Function
cusparseStatus_t cusparseScsrmv(cusparseHandle_t         handle,
                                cusparseOperation_t      transA,
                                int                      m,
                                int                      n,
                                int                      nnz,
                                const float*             alpha,
                                const cusparseMatDescr_t descrA,
                                const float*             csrSortedValA,
                                const int*               csrSortedRowPtrA,
                                const int*               csrSortedColIndA,
                                const float*             x,
                                const float*             beta,
                                float*                   y) {
  return musasparseScsrmv(handle, transA, m, n, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, x, beta, y);
}

cusparseStatus_t cusparseDcsrmv(cusparseHandle_t         handle,
                                cusparseOperation_t      transA,
                                int                      m,
                                int                      n,
                                int                      nnz,
                                const double*            alpha,
                                const cusparseMatDescr_t descrA,
                                const double*            csrSortedValA,
                                const int*               csrSortedRowPtrA,
                                const int*               csrSortedColIndA,
                                const double*            x,
                                const double*            beta,
                                double*                  y) {
  return musasparseDcsrmv(handle, transA, m, n, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, x, beta, y);
}

cusparseStatus_t cusparseCcsrmv(cusparseHandle_t         handle,
                                cusparseOperation_t      transA,
                                int                      m,
                                int                      n,
                                int                      nnz,
                                const cuComplex*         alpha,
                                const cusparseMatDescr_t descrA,
                                const cuComplex*         csrSortedValA,
                                const int*               csrSortedRowPtrA,
                                const int*               csrSortedColIndA,
                                const cuComplex*         x,
                                const cuComplex*         beta,
                                cuComplex*               y) {
  return musasparseCcsrmv(handle, transA, m, n, nnz, reinterpret_cast<const musaComplex*>(alpha), descrA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaComplex*>(x), reinterpret_cast<const musaComplex*>(beta), reinterpret_cast<musaComplex*>(y));
}

cusparseStatus_t cusparseZcsrmv(cusparseHandle_t         handle,
                                cusparseOperation_t      transA,
                                int                      m,
                                int                      n,
                                int                      nnz,
                                const cuDoubleComplex*   alpha,
                                const cusparseMatDescr_t descrA,
                                const cuDoubleComplex*   csrSortedValA,
                                const int*               csrSortedRowPtrA,
                                const int*               csrSortedColIndA,
                                const cuDoubleComplex*   x,
                                const cuDoubleComplex*   beta,
                                cuDoubleComplex*         y) {
  return musasparseZcsrmv(handle, transA, m, n, nnz, reinterpret_cast<const musaDoubleComplex*>(alpha), descrA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaDoubleComplex*>(x), reinterpret_cast<const musaDoubleComplex*>(beta), reinterpret_cast<musaDoubleComplex*>(y));
}

cusparseStatus_t cusparseCsrmvEx_bufferSize(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCsrmvEx(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCreateCsrsv2Info(csrsv2Info_t* info) {
  return musasparseCreateCsrsv2Info(info);
}

cusparseStatus_t cusparseDestroyCsrsv2Info(csrsv2Info_t info) {
  return musasparseDestroyCsrsv2Info(info);
}

cusparseStatus_t cusparseScsrsv2_bufferSize(cusparseHandle_t         handle,
                                            cusparseOperation_t      transA,
                                            int                      m,
                                            int                      nnz,
                                            const cusparseMatDescr_t descrA,
                                            float*                   csrSortedValA,
                                            const int*               csrSortedRowPtrA,
                                            const int*               csrSortedColIndA,
                                            csrsv2Info_t             info,
                                            int*                     pBufferSizeInBytes) {
  return musasparseScsrsv2_bufferSize(handle, transA, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseDcsrsv2_bufferSize(cusparseHandle_t         handle,
                                            cusparseOperation_t      transA,
                                            int                      m,
                                            int                      nnz,
                                            const cusparseMatDescr_t descrA,
                                            double*                  csrSortedValA,
                                            const int*               csrSortedRowPtrA,
                                            const int*               csrSortedColIndA,
                                            csrsv2Info_t             info,
                                            int*                     pBufferSizeInBytes) {
  return musasparseDcsrsv2_bufferSize(handle, transA, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseCcsrsv2_bufferSize(cusparseHandle_t         handle,
                                            cusparseOperation_t      transA,
                                            int                      m,
                                            int                      nnz,
                                            const cusparseMatDescr_t descrA,
                                            cuComplex*               csrSortedValA,
                                            const int*               csrSortedRowPtrA,
                                            const int*               csrSortedColIndA,
                                            csrsv2Info_t             info,
                                            int*                     pBufferSizeInBytes) {
  return musasparseCcsrsv2_bufferSize(handle, transA, m, nnz, descrA, reinterpret_cast<musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseZcsrsv2_bufferSize(cusparseHandle_t         handle,
                                            cusparseOperation_t      transA,
                                            int                      m,
                                            int                      nnz,
                                            const cusparseMatDescr_t descrA,
                                            cuDoubleComplex*         csrSortedValA,
                                            const int*               csrSortedRowPtrA,
                                            const int*               csrSortedColIndA,
                                            csrsv2Info_t             info,
                                            int*                     pBufferSizeInBytes) {
  return musasparseZcsrsv2_bufferSize(handle, transA, m, nnz, descrA, reinterpret_cast<musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseScsrsv2_analysis(cusparseHandle_t         handle,
                                          cusparseOperation_t      transA,
                                          int                      m,
                                          int                      nnz,
                                          const cusparseMatDescr_t descrA,
                                          const float*             csrSortedValA,
                                          const int*               csrSortedRowPtrA,
                                          const int*               csrSortedColIndA,
                                          csrsv2Info_t             info,
                                          cusparseSolvePolicy_t    policy,
                                          void*                    pBuffer) {
  return musasparseScsrsv2_analysis(handle, transA, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseDcsrsv2_analysis(cusparseHandle_t         handle,
                                          cusparseOperation_t      transA,
                                          int                      m,
                                          int                      nnz,
                                          const cusparseMatDescr_t descrA,
                                          const double*            csrSortedValA,
                                          const int*               csrSortedRowPtrA,
                                          const int*               csrSortedColIndA,
                                          csrsv2Info_t             info,
                                          cusparseSolvePolicy_t    policy,
                                          void*                    pBuffer) {
  return musasparseDcsrsv2_analysis(handle, transA, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseCcsrsv2_analysis(cusparseHandle_t         handle,
                                          cusparseOperation_t      transA,
                                          int                      m,
                                          int                      nnz,
                                          const cusparseMatDescr_t descrA,
                                          const cuComplex*         csrSortedValA,
                                          const int*               csrSortedRowPtrA,
                                          const int*               csrSortedColIndA,
                                          csrsv2Info_t             info,
                                          cusparseSolvePolicy_t    policy,
                                          void*                    pBuffer) {
  return musasparseCcsrsv2_analysis(handle, transA, m, nnz, descrA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseZcsrsv2_analysis(cusparseHandle_t         handle,
                                          cusparseOperation_t      transA,
                                          int                      m,
                                          int                      nnz,
                                          const cusparseMatDescr_t descrA,
                                          const cuDoubleComplex*   csrSortedValA,
                                          const int*               csrSortedRowPtrA,
                                          const int*               csrSortedColIndA,
                                          csrsv2Info_t             info,
                                          cusparseSolvePolicy_t    policy,
                                          void*                    pBuffer) {
  return musasparseZcsrsv2_analysis(handle, transA, m, nnz, descrA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseScsrsv2_solve(cusparseHandle_t         handle,
                                       cusparseOperation_t      transA,
                                       int                      m,
                                       int                      nnz,
                                       const float*             alpha,
                                       const cusparseMatDescr_t descrA,
                                       const float*             csrSortedValA,
                                       const int*               csrSortedRowPtrA,
                                       const int*               csrSortedColIndA,
                                       csrsv2Info_t             info,
                                       const float*             f,
                                       float*                   x,
                                       cusparseSolvePolicy_t    policy,
                                       void*                    pBuffer) {
  return musasparseScsrsv2_solve(handle, transA, m, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, f, x, policy, pBuffer);
}

cusparseStatus_t cusparseDcsrsv2_solve(cusparseHandle_t         handle,
                                       cusparseOperation_t      transA,
                                       int                      m,
                                       int                      nnz,
                                       const double*            alpha,
                                       const cusparseMatDescr_t descrA,
                                       const double*            csrSortedValA,
                                       const int*               csrSortedRowPtrA,
                                       const int*               csrSortedColIndA,
                                       csrsv2Info_t             info,
                                       const double*            f,
                                       double*                  x,
                                       cusparseSolvePolicy_t    policy,
                                       void*                    pBuffer) {
  return musasparseDcsrsv2_solve(handle, transA, m, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, f, x, policy, pBuffer);
}

cusparseStatus_t cusparseCcsrsv2_solve(cusparseHandle_t         handle,
                                       cusparseOperation_t      transA,
                                       int                      m,
                                       int                      nnz,
                                       const cuComplex*         alpha,
                                       const cusparseMatDescr_t descrA,
                                       const cuComplex*         csrSortedValA,
                                       const int*               csrSortedRowPtrA,
                                       const int*               csrSortedColIndA,
                                       csrsv2Info_t             info,
                                       const cuComplex*         f,
                                       cuComplex*               x,
                                       cusparseSolvePolicy_t    policy,
                                       void*                    pBuffer) {
  return musasparseCcsrsv2_solve(handle, transA, m, nnz, reinterpret_cast<const musaComplex*>(alpha), descrA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, reinterpret_cast<const musaComplex*>(f), reinterpret_cast<musaComplex*>(x), policy, pBuffer);
}

cusparseStatus_t cusparseZcsrsv2_solve(cusparseHandle_t         handle,
                                       cusparseOperation_t      transA,
                                       int                      m,
                                       int                      nnz,
                                       const cuDoubleComplex*   alpha,
                                       const cusparseMatDescr_t descrA,
                                       const cuDoubleComplex*   csrSortedValA,
                                       const int*               csrSortedRowPtrA,
                                       const int*               csrSortedColIndA,
                                       csrsv2Info_t             info,
                                       const cuDoubleComplex*   f,
                                       cuDoubleComplex*         x,
                                       cusparseSolvePolicy_t    policy,
                                       void*                    pBuffer) {
  return musasparseZcsrsv2_solve(handle, transA, m, nnz, reinterpret_cast<const musaDoubleComplex*>(alpha), descrA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, reinterpret_cast<const musaDoubleComplex*>(f), reinterpret_cast<musaDoubleComplex*>(x), policy, pBuffer);
}

cusparseStatus_t cusparseXcsrsv2_zeroPivot(cusparseHandle_t handle,
                                           csrsv2Info_t     info,
                                           int*             position) {
  return musasparseXcsrsv2_zeroPivot(handle, info, position);
}

// cuSPARSE Level3 Function
cusparseStatus_t cusparseScsrmm(cusparseHandle_t         handle,
                                cusparseOperation_t      transA,
                                int                      m,
                                int                      n,
                                int                      k,
                                int                      nnz,
                                const float*             alpha,
                                const cusparseMatDescr_t descrA,
                                const float*             csrSortedValA,
                                const int*               csrSortedRowPtrA,
                                const int*               csrSortedColIndA,
                                const float*             B,
                                int                      ldb,
                                const float*             beta,
                                float*                   C,
                                int                      ldc) {
  return musasparseScsrmm(handle, transA, m, n, k, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, B, ldb, beta, C, ldc);
}

cusparseStatus_t cusparseDcsrmm(cusparseHandle_t         handle,
                                cusparseOperation_t      transA,
                                int                      m,
                                int                      n,
                                int                      k,
                                int                      nnz,
                                const double*            alpha,
                                const cusparseMatDescr_t descrA,
                                const double*            csrSortedValA,
                                const int*               csrSortedRowPtrA,
                                const int*               csrSortedColIndA,
                                const double*            B,
                                int                      ldb,
                                const double*            beta,
                                double*                  C,
                                int                      ldc) {
  return musasparseDcsrmm(handle, transA, m, n, k, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, B, ldb, beta, C, ldc);
}

cusparseStatus_t cusparseCcsrmm(cusparseHandle_t         handle,
                                cusparseOperation_t      transA,
                                int                      m,
                                int                      n,
                                int                      k,
                                int                      nnz,
                                const cuComplex*         alpha,
                                const cusparseMatDescr_t descrA,
                                const cuComplex*         csrSortedValA,
                                const int*               csrSortedRowPtrA,
                                const int*               csrSortedColIndA,
                                const cuComplex*         B,
                                int                      ldb,
                                const cuComplex*         beta,
                                cuComplex*               C,
                                int                      ldc) {
  return musasparseCcsrmm(handle, transA, m, n, k, nnz, reinterpret_cast<const musaComplex*>(alpha), descrA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaComplex*>(B), ldb, reinterpret_cast<const musaComplex*>(beta), reinterpret_cast<musaComplex*>(C), ldc);
}

cusparseStatus_t cusparseZcsrmm(cusparseHandle_t         handle,
                                cusparseOperation_t      transA,
                                int                      m,
                                int                      n,
                                int                      k,
                                int                      nnz,
                                const cuDoubleComplex*   alpha,
                                const cusparseMatDescr_t descrA,
                                const cuDoubleComplex*   csrSortedValA,
                                const int*               csrSortedRowPtrA,
                                const int*               csrSortedColIndA,
                                const cuDoubleComplex*   B,
                                int                      ldb,
                                const cuDoubleComplex*   beta,
                                cuDoubleComplex*         C,
                                int                      ldc) {
  return musasparseZcsrmm(handle, transA, m, n, k, nnz, reinterpret_cast<const musaDoubleComplex*>(alpha), descrA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaDoubleComplex*>(B), ldb, reinterpret_cast<const musaDoubleComplex*>(beta), reinterpret_cast<musaDoubleComplex*>(C), ldc);
}

cusparseStatus_t cusparseScsrmm2(cusparseHandle_t         handle,
                                 cusparseOperation_t      transA,
                                 cusparseOperation_t      transB,
                                 int                      m,
                                 int                      n,
                                 int                      k,
                                 int                      nnz,
                                 const float*             alpha,
                                 const cusparseMatDescr_t descrA,
                                 const float*             csrSortedValA,
                                 const int*               csrSortedRowPtrA,
                                 const int*               csrSortedColIndA,
                                 const float*             B,
                                 int                      ldb,
                                 const float*             beta,
                                 float*                   C,
                                 int                      ldc) {
  return musasparseScsrmm2(handle, transA, transB, m, n, k, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, B, ldb, beta, C, ldc);
}

cusparseStatus_t cusparseDcsrmm2(cusparseHandle_t         handle,
                                 cusparseOperation_t      transA,
                                 cusparseOperation_t      transB,
                                 int                      m,
                                 int                      n,
                                 int                      k,
                                 int                      nnz,
                                 const double*            alpha,
                                 const cusparseMatDescr_t descrA,
                                 const double* csrSortedValA,
                                 const int*    csrSortedRowPtrA,
                                 const int*    csrSortedColIndA,
                                 const double* B,
                                 int           ldb,
                                 const double* beta,
                                 double*       C,
                                 int           ldc) {
  return musasparseDcsrmm2(handle, transA, transB, m, n, k, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, B, ldb, beta, C, ldc);
}

cusparseStatus_t cusparseCcsrmm2(cusparseHandle_t         handle,
                                 cusparseOperation_t      transA,
                                 cusparseOperation_t      transB,
                                 int                      m,
                                 int                      n,
                                 int                      k,
                                 int                      nnz,
                                 const cuComplex*         alpha,
                                 const cusparseMatDescr_t descrA,
                                 const cuComplex* csrSortedValA,
                                 const int*       csrSortedRowPtrA,
                                 const int*       csrSortedColIndA,
                                 const cuComplex* B,
                                 int              ldb,
                                 const cuComplex* beta,
                                 cuComplex*       C,
                                 int              ldc) {
  return musasparseCcsrmm2(handle, transA, transB, m, n, k, nnz, reinterpret_cast<const musaComplex*>(alpha), descrA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaComplex*>(B), ldb, reinterpret_cast<const musaComplex*>(beta), reinterpret_cast<musaComplex*>(C), ldc);
}

cusparseStatus_t cusparseZcsrmm2(cusparseHandle_t         handle,
                                 cusparseOperation_t      transA,
                                 cusparseOperation_t      transB,
                                 int                      m,
                                 int                      n,
                                 int                      k,
                                 int                      nnz,
                                 const cuDoubleComplex*   alpha,
                                 const cusparseMatDescr_t descrA,
                                 const cuDoubleComplex*   csrSortedValA,
                                 const int*               csrSortedRowPtrA,
                                 const int*               csrSortedColIndA,
                                 const cuDoubleComplex*   B,
                                 int                      ldb,
                                 const cuDoubleComplex*   beta,
                                 cuDoubleComplex*         C,
                                 int                      ldc) {
  return musasparseZcsrmm2(handle, transA, transB, m, n, k, nnz, reinterpret_cast<const musaDoubleComplex*>(alpha), descrA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaDoubleComplex*>(B), ldb, reinterpret_cast<const musaDoubleComplex*>(beta), reinterpret_cast<musaDoubleComplex*>(C), ldc);
}

cusparseStatus_t cusparseCreateCsrsm2Info(csrsm2Info_t* info) {
  return musasparseCreateCsrsm2Info(info);
}
cusparseStatus_t cusparseDestroyCsrsm2Info(csrsm2Info_t info) {
  return musasparseDestroyCsrsm2Info(info);
}

cusparseStatus_t cusparseScsrsm2_bufferSizeExt(cusparseHandle_t         handle,
                                               int                      algo,
                                               cusparseOperation_t      transA,
                                               cusparseOperation_t      transB,
                                               int                      m,
                                               int                      nrhs,
                                               int                      nnz,
                                               const float*             alpha,
                                               const cusparseMatDescr_t descrA,
                                               const float*             csrSortedValA,
                                               const int*               csrSortedRowPtrA,
                                               const int*               csrSortedColIndA,
                                               const float*             B,
                                               int                      ldb,
                                               csrsm2Info_t             info,
                                               cusparseSolvePolicy_t    policy,
                                               size_t*                  pBufferSize) {
  return musasparseScsrsm2_bufferSizeExt(handle, algo, transA, transB, m, nrhs, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, B, ldb, info, policy, pBufferSize);
}
cusparseStatus_t cusparseDcsrsm2_bufferSizeExt(cusparseHandle_t         handle,
                                               int                      algo,
                                               cusparseOperation_t      transA,
                                               cusparseOperation_t      transB,
                                               int                      m,
                                               int                      nrhs,
                                               int                      nnz,
                                               const double*            alpha,
                                               const cusparseMatDescr_t descrA,
                                               const double*            csrSortedValA,
                                               const int*               csrSortedRowPtrA,
                                               const int*               csrSortedColIndA,
                                               const double*            B,
                                               int                      ldb,
                                               csrsm2Info_t             info,
                                               cusparseSolvePolicy_t    policy,
                                               size_t*                  pBufferSize) {
  return musasparseDcsrsm2_bufferSizeExt(handle, algo, transA, transB, m, nrhs, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, B, ldb, info, policy, pBufferSize);
}
cusparseStatus_t cusparseCcsrsm2_bufferSizeExt(cusparseHandle_t         handle,
                                               int                      algo,
                                               cusparseOperation_t      transA,
                                               cusparseOperation_t      transB,
                                               int                      m,
                                               int                      nrhs,
                                               int                      nnz,
                                               const cuComplex*         alpha,
                                               const cusparseMatDescr_t descrA,
                                               const cuComplex*         csrSortedValA,
                                               const int*               csrSortedRowPtrA,
                                               const int*               csrSortedColIndA,
                                               const cuComplex*         B,
                                               int                      ldb,
                                               csrsm2Info_t             info,
                                               cusparseSolvePolicy_t    policy,
                                               size_t*                  pBufferSize) {
  return musasparseCcsrsm2_bufferSizeExt(handle, algo, transA, transB, m, nrhs, nnz, reinterpret_cast<const musaComplex*>(alpha), descrA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaComplex*>(B), ldb, info, policy, pBufferSize);
}
cusparseStatus_t cusparseZcsrsm2_bufferSizeExt(cusparseHandle_t         handle,
                                               int                      algo,
                                               cusparseOperation_t      transA,
                                               cusparseOperation_t      transB,
                                               int                      m,
                                               int                      nrhs,
                                               int                      nnz,
                                               const cuDoubleComplex*   alpha,
                                               const cusparseMatDescr_t descrA,
                                               const cuDoubleComplex*   csrSortedValA,
                                               const int*               csrSortedRowPtrA,
                                               const int*               csrSortedColIndA,
                                               const cuDoubleComplex*   B,
                                               int                      ldb,
                                               csrsm2Info_t             info,
                                               cusparseSolvePolicy_t    policy,
                                               size_t*                  pBufferSize) {
  return musasparseZcsrsm2_bufferSizeExt(handle, algo, transA, transB, m, nrhs, nnz, reinterpret_cast<const musaDoubleComplex*>(alpha), descrA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaDoubleComplex*>(B), ldb, info, policy, pBufferSize);
}

cusparseStatus_t cusparseScsrsm2_analysis(cusparseHandle_t         handle,
                                          int                      algo,
                                          cusparseOperation_t      transA,
                                          cusparseOperation_t      transB,
                                          int                      m,
                                          int                      nrhs,
                                          int                      nnz,
                                          const float*             alpha,
                                          const cusparseMatDescr_t descrA,
                                          const float*             csrSortedValA,
                                          const int*               csrSortedRowPtrA,
                                          const int*               csrSortedColIndA,
                                          const float*             B,
                                          int                      ldb,
                                          csrsm2Info_t             info,
                                          cusparseSolvePolicy_t    policy,
                                          void*                    pBuffer) {
  return musasparseScsrsm2_analysis(handle, algo, transA, transB, m, nrhs, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, B, ldb, info, policy, pBuffer);
}
cusparseStatus_t cusparseDcsrsm2_analysis(cusparseHandle_t         handle,
                                          int                      algo,
                                          cusparseOperation_t      transA,
                                          cusparseOperation_t      transB,
                                          int                      m,
                                          int                      nrhs,
                                          int                      nnz,
                                          const double*            alpha,
                                          const cusparseMatDescr_t descrA,
                                          const double*            csrSortedValA,
                                          const int*               csrSortedRowPtrA,
                                          const int*               csrSortedColIndA,
                                          const double*            B,
                                          int                      ldb,
                                          csrsm2Info_t             info,
                                          cusparseSolvePolicy_t    policy,
                                          void*                    pBuffer) {
  return musasparseDcsrsm2_analysis(handle, algo, transA, transB, m, nrhs, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, B, ldb, info, policy, pBuffer);
}
cusparseStatus_t cusparseCcsrsm2_analysis(cusparseHandle_t         handle,
                                          int                      algo,
                                          cusparseOperation_t      transA,
                                          cusparseOperation_t      transB,
                                          int                      m,
                                          int                      nrhs,
                                          int                      nnz,
                                          const cuComplex*         alpha,
                                          const cusparseMatDescr_t descrA,
                                          const cuComplex*         csrSortedValA,
                                          const int*               csrSortedRowPtrA,
                                          const int*               csrSortedColIndA,
                                          const cuComplex*         B,
                                          int                      ldb,
                                          csrsm2Info_t             info,
                                          cusparseSolvePolicy_t    policy,
                                          void*                    pBuffer) {
  return musasparseCcsrsm2_analysis(handle, algo, transA, transB, m, nrhs, nnz, reinterpret_cast<const musaComplex*>(alpha), descrA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaComplex*>(B), ldb, info, policy, pBuffer);
}
cusparseStatus_t cusparseZcsrsm2_analysis(cusparseHandle_t         handle,
                                          int                      algo,
                                          cusparseOperation_t      transA,
                                          cusparseOperation_t      transB,
                                          int                      m,
                                          int                      nrhs,
                                          int                      nnz,
                                          const cuDoubleComplex*   alpha,
                                          const cusparseMatDescr_t descrA,
                                          const cuDoubleComplex*   csrSortedValA,
                                          const int*               csrSortedRowPtrA,
                                          const int*               csrSortedColIndA,
                                          const cuDoubleComplex*   B,
                                          int                      ldb,
                                          csrsm2Info_t             info,
                                          cusparseSolvePolicy_t    policy,
                                          void*                    pBuffer) {
  return musasparseZcsrsm2_analysis(handle, algo, transA, transB, m, nrhs, nnz, reinterpret_cast<const musaDoubleComplex*>(alpha), descrA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaDoubleComplex*>(B), ldb, info, policy, pBuffer);
}

cusparseStatus_t cusparseScsrsm2_solve(cusparseHandle_t         handle,
                                       int                      algo,
                                       cusparseOperation_t      transA,
                                       cusparseOperation_t      transB,
                                       int                      m,
                                       int                      nrhs,
                                       int                      nnz,
                                       const float*             alpha,
                                       const cusparseMatDescr_t descrA,
                                       const float*             csrSortedValA,
                                       const int*               csrSortedRowPtrA,
                                       const int*               csrSortedColIndA,
                                       float*                   B,
                                       int                      ldb,
                                       csrsm2Info_t             info,
                                       cusparseSolvePolicy_t    policy,
                                       void*                    pBuffer) {
  return musasparseScsrsm2_solve(handle, algo, transA, transB, m, nrhs, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, B, ldb, info, policy, pBuffer);
}
cusparseStatus_t cusparseDcsrsm2_solve(cusparseHandle_t         handle,
                                       int                      algo,
                                       cusparseOperation_t      transA,
                                       cusparseOperation_t      transB,
                                       int                      m,
                                       int                      nrhs,
                                       int                      nnz,
                                       const double*            alpha,
                                       const cusparseMatDescr_t descrA,
                                       const double*            csrSortedValA,
                                       const int*               csrSortedRowPtrA,
                                       const int*               csrSortedColIndA,
                                       double*                  B,
                                       int                      ldb,
                                       csrsm2Info_t             info,
                                       cusparseSolvePolicy_t    policy,
                                       void*                    pBuffer) {
  return musasparseDcsrsm2_solve(handle, algo, transA, transB, m, nrhs, nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, B, ldb, info, policy, pBuffer);
}
cusparseStatus_t cusparseCcsrsm2_solve(cusparseHandle_t         handle,
                                       int                      algo,
                                       cusparseOperation_t      transA,
                                       cusparseOperation_t      transB,
                                       int                      m,
                                       int                      nrhs,
                                       int                      nnz,
                                       const cuComplex*         alpha,
                                       const cusparseMatDescr_t descrA,
                                       const cuComplex*         csrSortedValA,
                                       const int*               csrSortedRowPtrA,
                                       const int*               csrSortedColIndA,
                                       cuComplex*               B,
                                       int                      ldb,
                                       csrsm2Info_t             info,
                                       cusparseSolvePolicy_t    policy,
                                       void*                    pBuffer) {
  return musasparseCcsrsm2_solve(handle, algo, transA, transB, m, nrhs, nnz, reinterpret_cast<const musaComplex*>(alpha), descrA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<musaComplex*>(B), ldb, info, policy, pBuffer);
}
cusparseStatus_t cusparseZcsrsm2_solve(cusparseHandle_t         handle,
                                       int                      algo,
                                       cusparseOperation_t      transA,
                                       cusparseOperation_t      transB,
                                       int                      m,
                                       int                      nrhs,
                                       int                      nnz,
                                       const cuDoubleComplex*   alpha,
                                       const cusparseMatDescr_t descrA,
                                       const cuDoubleComplex*   csrSortedValA,
                                       const int*               csrSortedRowPtrA,
                                       const int*               csrSortedColIndA,
                                       cuDoubleComplex*         B,
                                       int                      ldb,
                                       csrsm2Info_t             info,
                                       cusparseSolvePolicy_t    policy,
                                       void*                    pBuffer) {
  return musasparseZcsrsm2_solve(handle, algo, transA, transB, m, nrhs, nnz, reinterpret_cast<const musaDoubleComplex*>(alpha), descrA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<musaDoubleComplex*>(B), ldb, info, policy, pBuffer);
}

cusparseStatus_t cusparseXcsrsm2_zeroPivot(cusparseHandle_t handle,
                                           csrsm2Info_t     info,
                                           int* position) {
  return musasparseXcsrsm2_zeroPivot(handle, info, position);
}

// cuSPARSE Extra Function
cusparseStatus_t cusparseXcsrgeamNnz(cusparseHandle_t         handle,
                                     int                      m,
                                     int                      n,
                                     const cusparseMatDescr_t descrA,
                                     int                      nnzA,
                                     const int*               csrSortedRowPtrA,
                                     const int*               csrSortedColIndA,
                                     const cusparseMatDescr_t descrB,
                                     int                      nnzB,
                                     const int*               csrSortedRowPtrB,
                                     const int*               csrSortedColIndB,
                                     const cusparseMatDescr_t descrC,
                                     int*                     csrSortedRowPtrC,
                                     int*                     nnzTotalDevHostPtr) {
  return musasparseXcsrgeamNnz(handle, m, n, descrA, nnzA, csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedRowPtrC, nnzTotalDevHostPtr);
}

cusparseStatus_t cusparseScsrgeam(cusparseHandle_t         handle,
                                  int                      m,
                                  int                      n,
                                  const float*             alpha,
                                  const cusparseMatDescr_t descrA,
                                  int                      nnzA,
                                  const float*             csrSortedValA,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  const float*             beta,
                                  const cusparseMatDescr_t descrB,
                                  int                      nnzB,
                                  const float*             csrSortedValB,
                                  const int*               csrSortedRowPtrB,
                                  const int*               csrSortedColIndB,
                                  const cusparseMatDescr_t descrC,
                                  float*                   csrSortedValC,
                                  int*                     csrSortedRowPtrC,
                                  int*                     csrSortedColIndC) {
  return musasparseScsrgeam(handle, m, n, alpha, descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, beta, descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedValC, csrSortedRowPtrC, csrSortedColIndC);
}

cusparseStatus_t cusparseDcsrgeam(cusparseHandle_t         handle,
                                  int                      m,
                                  int                      n,
                                  const double*            alpha,
                                  const cusparseMatDescr_t descrA,
                                  int                      nnzA,
                                  const double*            csrSortedValA,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  const double*            beta,
                                  const cusparseMatDescr_t descrB,
                                  int                      nnzB,
                                  const double*            csrSortedValB,
                                  const int*               csrSortedRowPtrB,
                                  const int*               csrSortedColIndB,
                                  const cusparseMatDescr_t descrC,
                                  double*                  csrSortedValC,
                                  int*                     csrSortedRowPtrC,
                                  int*                     csrSortedColIndC) {
  return musasparseDcsrgeam(handle, m, n, alpha, descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, beta, descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedValC, csrSortedRowPtrC, csrSortedColIndC);
}

cusparseStatus_t cusparseCcsrgeam(cusparseHandle_t         handle,
                                  int                      m,
                                  int                      n,
                                  const cuComplex*         alpha,
                                  const cusparseMatDescr_t descrA,
                                  int                      nnzA,
                                  const cuComplex*         csrSortedValA,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  const cuComplex*         beta,
                                  const cusparseMatDescr_t descrB,
                                  int                      nnzB,
                                  const cuComplex*         csrSortedValB,
                                  const int*               csrSortedRowPtrB,
                                  const int*               csrSortedColIndB,
                                  const cusparseMatDescr_t descrC,
                                  cuComplex*               csrSortedValC,
                                  int*                     csrSortedRowPtrC,
                                  int*                     csrSortedColIndC) {
  return musasparseCcsrgeam(handle, m, n, reinterpret_cast<const musaComplex*>(alpha), descrA, nnzA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaComplex*>(beta), descrB, nnzB, reinterpret_cast<const musaComplex*>(csrSortedValB), csrSortedRowPtrB, csrSortedColIndB, descrC, reinterpret_cast<musaComplex*>(csrSortedValC), csrSortedRowPtrC, csrSortedColIndC);
}

cusparseStatus_t cusparseZcsrgeam(cusparseHandle_t         handle,
                                  int                      m,
                                  int                      n,
                                  const cuDoubleComplex*   alpha,
                                  const cusparseMatDescr_t descrA,
                                  int                      nnzA,
                                  const cuDoubleComplex*   csrSortedValA,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  const cuDoubleComplex*   beta,
                                  const cusparseMatDescr_t descrB,
                                  int                      nnzB,
                                  const cuDoubleComplex*   csrSortedValB,
                                  const int*               csrSortedRowPtrB,
                                  const int*               csrSortedColIndB,
                                  const cusparseMatDescr_t descrC,
                                  cuDoubleComplex*         csrSortedValC,
                                  int*                     csrSortedRowPtrC,
                                  int*                     csrSortedColIndC) {
  return musasparseZcsrgeam(handle, m, n, reinterpret_cast<const musaDoubleComplex*>(alpha), descrA, nnzA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaDoubleComplex*>(beta), descrB, nnzB, reinterpret_cast<const musaDoubleComplex*>(csrSortedValB), csrSortedRowPtrB, csrSortedColIndB, descrC, reinterpret_cast<musaDoubleComplex*>(csrSortedValC), csrSortedRowPtrC, csrSortedColIndC);
}

cusparseStatus_t cusparseScsrgeam2_bufferSizeExt(cusparseHandle_t         handle,
                                                 int                      m,
                                                 int                      n,
                                                 const float*             alpha,
                                                 const cusparseMatDescr_t descrA,
                                                 int                      nnzA,
                                                 const float*             csrSortedValA,
                                                 const int*               csrSortedRowPtrA,
                                                 const int*               csrSortedColIndA,
                                                 const float*             beta,
                                                 const cusparseMatDescr_t descrB,
                                                 int                      nnzB,
                                                 const float*             csrSortedValB,
                                                 const int*               csrSortedRowPtrB,
                                                 const int*               csrSortedColIndB,
                                                 const cusparseMatDescr_t descrC,
                                                 const float*             csrSortedValC,
                                                 const int*               csrSortedRowPtrC,
                                                 const int*               csrSortedColIndC,
                                                 size_t*                  pBufferSizeInBytes) {
  return musasparseScsrgeam2_bufferSizeExt(handle, m, n, alpha, descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, beta, descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedValC, csrSortedRowPtrC, csrSortedColIndC, pBufferSizeInBytes);
}

cusparseStatus_t cusparseDcsrgeam2_bufferSizeExt(cusparseHandle_t         handle,
                                                 int                      m,
                                                 int                      n,
                                                 const double*            alpha,
                                                 const cusparseMatDescr_t descrA,
                                                 int                      nnzA,
                                                 const double*            csrSortedValA,
                                                 const int*               csrSortedRowPtrA,
                                                 const int*               csrSortedColIndA,
                                                 const double*            beta,
                                                 const cusparseMatDescr_t descrB,
                                                 int                      nnzB,
                                                 const double*            csrSortedValB,
                                                 const int*               csrSortedRowPtrB,
                                                 const int*               csrSortedColIndB,
                                                 const cusparseMatDescr_t descrC,
                                                 const double*            csrSortedValC,
                                                 const int*               csrSortedRowPtrC,
                                                 const int*               csrSortedColIndC,
                                                 size_t*                  pBufferSizeInBytes) {
  return musasparseDcsrgeam2_bufferSizeExt(handle, m, n, alpha, descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, beta, descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedValC, csrSortedRowPtrC, csrSortedColIndC, pBufferSizeInBytes);
}

cusparseStatus_t cusparseCcsrgeam2_bufferSizeExt(cusparseHandle_t         handle,
                                                 int                      m,
                                                 int                      n,
                                                 const cuComplex*         alpha,
                                                 const cusparseMatDescr_t descrA,
                                                 int                      nnzA,
                                                 const cuComplex*         csrSortedValA,
                                                 const int*               csrSortedRowPtrA,
                                                 const int*               csrSortedColIndA,
                                                 const cuComplex*         beta,
                                                 const cusparseMatDescr_t descrB,
                                                 int                      nnzB,
                                                 const cuComplex*         csrSortedValB,
                                                 const int*               csrSortedRowPtrB,
                                                 const int*               csrSortedColIndB,
                                                 const cusparseMatDescr_t descrC,
                                                 const cuComplex*         csrSortedValC,
                                                 const int*               csrSortedRowPtrC,
                                                 const int*               csrSortedColIndC,
                                                 size_t*                  pBufferSizeInBytes) {
  return musasparseCcsrgeam2_bufferSizeExt(handle, m, n, reinterpret_cast<const musaComplex*>(alpha), descrA, nnzA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaComplex*>(beta), descrB, nnzB, reinterpret_cast<const musaComplex*>(csrSortedValB), csrSortedRowPtrB, csrSortedColIndB, descrC, reinterpret_cast<const musaComplex*>(csrSortedValC), csrSortedRowPtrC, csrSortedColIndC, pBufferSizeInBytes);
}

cusparseStatus_t cusparseZcsrgeam2_bufferSizeExt(cusparseHandle_t         handle,
                                                 int                      m,
                                                 int                      n,
                                                 const cuDoubleComplex*   alpha,
                                                 const cusparseMatDescr_t descrA,
                                                 int                      nnzA,
                                                 const cuDoubleComplex*   csrSortedValA,
                                                 const int*               csrSortedRowPtrA,
                                                 const int*               csrSortedColIndA,
                                                 const cuDoubleComplex*   beta,
                                                 const cusparseMatDescr_t descrB,
                                                 int                      nnzB,
                                                 const cuDoubleComplex*   csrSortedValB,
                                                 const int*               csrSortedRowPtrB,
                                                 const int*               csrSortedColIndB,
                                                 const cusparseMatDescr_t descrC,
                                                 const cuDoubleComplex*   csrSortedValC,
                                                 const int*               csrSortedRowPtrC,
                                                 const int*               csrSortedColIndC,
                                                 size_t*                  pBufferSizeInBytes) {
  return musasparseZcsrgeam2_bufferSizeExt(handle, m, n, reinterpret_cast<const musaDoubleComplex*>(alpha), descrA, nnzA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaDoubleComplex*>(beta), descrB, nnzB, reinterpret_cast<const musaDoubleComplex*>(csrSortedValB), csrSortedRowPtrB, csrSortedColIndB, descrC, reinterpret_cast<const musaDoubleComplex*>(csrSortedValC), csrSortedRowPtrC, csrSortedColIndC, pBufferSizeInBytes);
}

cusparseStatus_t cusparseXcsrgeam2Nnz(cusparseHandle_t         handle,
                                      int                      m,
                                      int                      n,
                                      const cusparseMatDescr_t descrA,
                                      int                      nnzA,
                                      const int*               csrSortedRowPtrA,
                                      const int*               csrSortedColIndA,
                                      const cusparseMatDescr_t descrB,
                                      int                      nnzB,
                                      const int*               csrSortedRowPtrB,
                                      const int*               csrSortedColIndB,
                                      const cusparseMatDescr_t descrC,
                                      int*                     csrSortedRowPtrC,
                                      int*                     nnzTotalDevHostPtr,
                                      void*                    workspace) {
  return musasparseXcsrgeam2Nnz(handle, m, n, descrA, nnzA, csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedRowPtrC, nnzTotalDevHostPtr, workspace);
}

cusparseStatus_t cusparseScsrgeam2(cusparseHandle_t         handle,
                                   int                      m,
                                   int                      n,
                                   const float*             alpha,
                                   const cusparseMatDescr_t descrA,
                                   int                      nnzA,
                                   const float*             csrSortedValA,
                                   const int*               csrSortedRowPtrA,
                                   const int*               csrSortedColIndA,
                                   const float*             beta,
                                   const cusparseMatDescr_t descrB,
                                   int                      nnzB,
                                   const float*             csrSortedValB,
                                   const int*               csrSortedRowPtrB,
                                   const int*               csrSortedColIndB,
                                   const cusparseMatDescr_t descrC,
                                   float*                   csrSortedValC,
                                   int*                     csrSortedRowPtrC,
                                   int*                     csrSortedColIndC,
                                   void*                    pBuffer) {
  return musasparseScsrgeam2(handle, m, n, alpha, descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, beta, descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedValC, csrSortedRowPtrC, csrSortedColIndC, pBuffer);
}

cusparseStatus_t cusparseDcsrgeam2(cusparseHandle_t         handle,
                                   int                      m,
                                   int                      n,
                                   const double*            alpha,
                                   const cusparseMatDescr_t descrA,
                                   int                      nnzA,
                                   const double*            csrSortedValA,
                                   const int*               csrSortedRowPtrA,
                                   const int*               csrSortedColIndA,
                                   const double*            beta,
                                   const cusparseMatDescr_t descrB,
                                   int                      nnzB,
                                   const double*            csrSortedValB,
                                   const int*               csrSortedRowPtrB,
                                   const int*               csrSortedColIndB,
                                   const cusparseMatDescr_t descrC,
                                   double*                  csrSortedValC,
                                   int*                     csrSortedRowPtrC,
                                   int*                     csrSortedColIndC,
                                   void*                    pBuffer) {
  return musasparseDcsrgeam2(handle, m, n, alpha, descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, beta, descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedValC, csrSortedRowPtrC, csrSortedColIndC, pBuffer);
}

cusparseStatus_t cusparseCcsrgeam2(cusparseHandle_t         handle,
                                   int                      m,
                                   int                      n,
                                   const cuComplex*         alpha,
                                   const cusparseMatDescr_t descrA,
                                   int                      nnzA,
                                   const cuComplex*         csrSortedValA,
                                   const int*               csrSortedRowPtrA,
                                   const int*               csrSortedColIndA,
                                   const cuComplex*         beta,
                                   const cusparseMatDescr_t descrB,
                                   int                      nnzB,
                                   const cuComplex*         csrSortedValB,
                                   const int*               csrSortedRowPtrB,
                                   const int*               csrSortedColIndB,
                                   const cusparseMatDescr_t descrC,
                                   cuComplex*               csrSortedValC,
                                   int*                     csrSortedRowPtrC,
                                   int*                     csrSortedColIndC,
                                   void*                    pBuffer) {
  return musasparseCcsrgeam2(handle, m, n, reinterpret_cast<const musaComplex*>(alpha), descrA, nnzA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaComplex*>(beta), descrB, nnzB, reinterpret_cast<const musaComplex*>(csrSortedValB), csrSortedRowPtrB, csrSortedColIndB, descrC, reinterpret_cast<musaComplex*>(csrSortedValC), csrSortedRowPtrC, csrSortedColIndC, pBuffer);
}

cusparseStatus_t cusparseZcsrgeam2(cusparseHandle_t         handle,
                                   int                      m,
                                   int                      n,
                                   const cuDoubleComplex*   alpha,
                                   const cusparseMatDescr_t descrA,
                                   int                      nnzA,
                                   const cuDoubleComplex*   csrSortedValA,
                                   const int*               csrSortedRowPtrA,
                                   const int*               csrSortedColIndA,
                                   const cuDoubleComplex*   beta,
                                   const cusparseMatDescr_t descrB,
                                   int                      nnzB,
                                   const cuDoubleComplex*   csrSortedValB,
                                   const int*               csrSortedRowPtrB,
                                   const int*               csrSortedColIndB,
                                   const cusparseMatDescr_t descrC,
                                   cuDoubleComplex*         csrSortedValC,
                                   int*                     csrSortedRowPtrC,
                                   int*                     csrSortedColIndC,
                                   void*                    pBuffer) {
  return musasparseZcsrgeam2(handle, m, n, reinterpret_cast<const musaDoubleComplex*>(alpha), descrA, nnzA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<const musaDoubleComplex*>(beta), descrB, nnzB, reinterpret_cast<const musaDoubleComplex*>(csrSortedValB), csrSortedRowPtrB, csrSortedColIndB, descrC, reinterpret_cast<musaDoubleComplex*>(csrSortedValC), csrSortedRowPtrC, csrSortedColIndC, pBuffer);
}

cusparseStatus_t cusparseXcsrgemmNnz(cusparseHandle_t         handle,
                                     cusparseOperation_t      transA,
                                     cusparseOperation_t      transB,
                                     int                      m,
                                     int                      n,
                                     int                      k,
                                     const cusparseMatDescr_t descrA,
                                     const int                nnzA,
                                     const int*               csrSortedRowPtrA,
                                     const int*               csrSortedColIndA,
                                     const cusparseMatDescr_t descrB,
                                     const int                nnzB,
                                     const int*               csrSortedRowPtrB,
                                     const int*               csrSortedColIndB,
                                     const cusparseMatDescr_t descrC,
                                     int*                     csrSortedRowPtrC,
                                     int*                     nnzTotalDevHostPtr) {
  return musasparseXcsrgemmNnz(handle, transA, transB, m, n, k, descrA, nnzA, csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedRowPtrC, nnzTotalDevHostPtr);
}

cusparseStatus_t cusparseScsrgemm(cusparseHandle_t         handle,
                                  cusparseOperation_t      transA,
                                  cusparseOperation_t      transB,
                                  int                      m,
                                  int                      n,
                                  int                      k,
                                  const cusparseMatDescr_t descrA,
                                  const int                nnzA,
                                  const float*             csrSortedValA,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  const cusparseMatDescr_t descrB,
                                  const int                nnzB,
                                  const float*             csrSortedValB,
                                  const int*               csrSortedRowPtrB,
                                  const int*               csrSortedColIndB,
                                  const cusparseMatDescr_t descrC,
                                  float*                   csrSortedValC,
                                  const int*               csrSortedRowPtrC,
                                  int*                     csrSortedColIndC) {
  return musasparseScsrgemm(handle, transA, transB, m, n, k, descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedValC, csrSortedRowPtrC, csrSortedColIndC);
}

cusparseStatus_t cusparseDcsrgemm(cusparseHandle_t         handle,
                                  cusparseOperation_t      transA,
                                  cusparseOperation_t      transB,
                                  int                      m,
                                  int                      n,
                                  int                      k,
                                  const cusparseMatDescr_t descrA,
                                  int                      nnzA,
                                  const double*            csrSortedValA,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  const cusparseMatDescr_t descrB,
                                  int                      nnzB,
                                  const double*            csrSortedValB,
                                  const int*               csrSortedRowPtrB,
                                  const int*               csrSortedColIndB,
                                  const cusparseMatDescr_t descrC,
                                  double*                  csrSortedValC,
                                  const int*               csrSortedRowPtrC,
                                  int*                     csrSortedColIndC) {
  return musasparseDcsrgemm(handle, transA, transB, m, n, k, descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedValC, csrSortedRowPtrC, csrSortedColIndC);
}

cusparseStatus_t cusparseCcsrgemm(cusparseHandle_t         handle,
                                  cusparseOperation_t      transA,
                                  cusparseOperation_t      transB,
                                  int                      m,
                                  int                      n,
                                  int                      k,
                                  const cusparseMatDescr_t descrA,
                                  int                      nnzA,
                                  const cuComplex*         csrSortedValA,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  const cusparseMatDescr_t descrB,
                                  int                      nnzB,
                                  const cuComplex*         csrSortedValB,
                                  const int*               csrSortedRowPtrB,
                                  const int*               csrSortedColIndB,
                                  const cusparseMatDescr_t descrC,
                                  cuComplex*               csrSortedValC,
                                  const int*               csrSortedRowPtrC,
                                  int*                     csrSortedColIndC) {
  return musasparseCcsrgemm(handle, transA, transB, m, n, k, descrA, nnzA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, reinterpret_cast<const musaComplex*>(csrSortedValB), csrSortedRowPtrB, csrSortedColIndB, descrC, reinterpret_cast<musaComplex*>(csrSortedValC), csrSortedRowPtrC, csrSortedColIndC);
}

cusparseStatus_t cusparseZcsrgemm(cusparseHandle_t         handle,
                                  cusparseOperation_t      transA,
                                  cusparseOperation_t      transB,
                                  int                      m,
                                  int                      n,
                                  int                      k,
                                  const cusparseMatDescr_t descrA,
                                  int                      nnzA,
                                  const cuDoubleComplex*   csrSortedValA,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  const cusparseMatDescr_t descrB,
                                  int                      nnzB,
                                  const cuDoubleComplex*   csrSortedValB,
                                  const int*               csrSortedRowPtrB,
                                  const int*               csrSortedColIndB,
                                  const cusparseMatDescr_t descrC,
                                  cuDoubleComplex*         csrSortedValC,
                                  const int*               csrSortedRowPtrC,
                                  int*                     csrSortedColIndC) {
  return musasparseZcsrgemm(handle, transA, transB, m, n, k, descrA, nnzA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, reinterpret_cast<const musaDoubleComplex*>(csrSortedValB), csrSortedRowPtrB, csrSortedColIndB, descrC, reinterpret_cast<musaDoubleComplex*>(csrSortedValC), csrSortedRowPtrC, csrSortedColIndC);
}

cusparseStatus_t cusparseCreateCsrgemm2Info(csrgemm2Info_t* info) {
  return musasparseCreateCsrgemm2Info(info);
}

cusparseStatus_t cusparseDestroyCsrgemm2Info(csrgemm2Info_t info) {
  return musasparseDestroyCsrgemm2Info(info);
}

cusparseStatus_t cusparseScsrgemm2_bufferSizeExt(cusparseHandle_t         handle,
                                                 int                      m,
                                                 int                      n,
                                                 int                      k,
                                                 const float*             alpha,
                                                 const cusparseMatDescr_t descrA,
                                                 int                      nnzA,
                                                 const int*               csrSortedRowPtrA,
                                                 const int*               csrSortedColIndA,
                                                 const cusparseMatDescr_t descrB,
                                                 int                      nnzB,
                                                 const int*               csrSortedRowPtrB,
                                                 const int*               csrSortedColIndB,
                                                 const float*             beta,
                                                 const cusparseMatDescr_t descrD,
                                                 int                      nnzD,
                                                 const int*               csrSortedRowPtrD,
                                                 const int*               csrSortedColIndD,
                                                 csrgemm2Info_t           info,
                                                 size_t*                  pBufferSizeInBytes) {
  return musasparseScsrgemm2_bufferSizeExt(handle, m, n, k, alpha, descrA, nnzA, csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB, beta, descrD, nnzD, csrSortedRowPtrD, csrSortedColIndD, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseDcsrgemm2_bufferSizeExt(cusparseHandle_t         handle,
                                                 int                      m,
                                                 int                      n,
                                                 int                      k,
                                                 const double*            alpha,
                                                 const cusparseMatDescr_t descrA,
                                                 int                      nnzA,
                                                 const int*               csrSortedRowPtrA,
                                                 const int*               csrSortedColIndA,
                                                 const cusparseMatDescr_t descrB,
                                                 int                      nnzB,
                                                 const int*               csrSortedRowPtrB,
                                                 const int*               csrSortedColIndB,
                                                 const double*            beta,
                                                 const cusparseMatDescr_t descrD,
                                                 int                      nnzD,
                                                 const int*               csrSortedRowPtrD,
                                                 const int*               csrSortedColIndD,
                                                 csrgemm2Info_t           info,
                                                 size_t*                  pBufferSizeInBytes) {
  return musasparseDcsrgemm2_bufferSizeExt(handle, m, n, k, alpha, descrA, nnzA, csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB, beta, descrD, nnzD, csrSortedRowPtrD, csrSortedColIndD, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseCcsrgemm2_bufferSizeExt(cusparseHandle_t         handle,
                                                 int                      m,
                                                 int                      n,
                                                 int                      k,
                                                 const cuComplex*         alpha,
                                                 const cusparseMatDescr_t descrA,
                                                 int                      nnzA,
                                                 const int*               csrSortedRowPtrA,
                                                 const int*               csrSortedColIndA,
                                                 const cusparseMatDescr_t descrB,
                                                 int                      nnzB,
                                                 const int*               csrSortedRowPtrB,
                                                 const int*               csrSortedColIndB,
                                                 const cuComplex*         beta,
                                                 const cusparseMatDescr_t descrD,
                                                 int                      nnzD,
                                                 const int*               csrSortedRowPtrD,
                                                 const int*               csrSortedColIndD,
                                                 csrgemm2Info_t           info,
                                                 size_t*                  pBufferSizeInBytes) {
  return musasparseCcsrgemm2_bufferSizeExt(handle, m, n, k, reinterpret_cast<const musaComplex*>(alpha), descrA, nnzA, csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB, reinterpret_cast<const musaComplex*>(beta), descrD, nnzD, csrSortedRowPtrD, csrSortedColIndD, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseZcsrgemm2_bufferSizeExt(cusparseHandle_t         handle,
                                                 int                      m,
                                                 int                      n,
                                                 int                      k,
                                                 const cuDoubleComplex*   alpha,
                                                 const cusparseMatDescr_t descrA,
                                                 int                      nnzA,
                                                 const int*               csrSortedRowPtrA,
                                                 const int*               csrSortedColIndA,
                                                 const cusparseMatDescr_t descrB,
                                                 int                      nnzB,
                                                 const int*               csrSortedRowPtrB,
                                                 const int*               csrSortedColIndB,
                                                 const cuDoubleComplex*   beta,
                                                 const cusparseMatDescr_t descrD,
                                                 int                      nnzD,
                                                 const int*               csrSortedRowPtrD,
                                                 const int*               csrSortedColIndD,
                                                 csrgemm2Info_t           info,
                                                 size_t*                  pBufferSizeInBytes) {
  return musasparseZcsrgemm2_bufferSizeExt(handle, m, n, k, reinterpret_cast<const musaDoubleComplex*>(alpha), descrA, nnzA, csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB, reinterpret_cast<const musaDoubleComplex*>(beta), descrD, nnzD, csrSortedRowPtrD, csrSortedColIndD, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseXcsrgemm2Nnz(cusparseHandle_t         handle,
                                      int                      m,
                                      int                      n,
                                      int                      k,
                                      const cusparseMatDescr_t descrA,
                                      int                      nnzA,
                                      const int*               csrSortedRowPtrA,
                                      const int*               csrSortedColIndA,
                                      const cusparseMatDescr_t descrB,
                                      int                      nnzB,
                                      const int*               csrSortedRowPtrB,
                                      const int*               csrSortedColIndB,
                                      const cusparseMatDescr_t descrD,
                                      int                      nnzD,
                                      const int*               csrSortedRowPtrD,
                                      const int*               csrSortedColIndD,
                                      const cusparseMatDescr_t descrC,
                                      int*                     csrSortedRowPtrC,
                                      int*                     nnzTotalDevHostPtr,
                                      const csrgemm2Info_t     info,
                                      void*                    pBuffer) {
  return musasparseXcsrgemm2Nnz(handle, m, n, k, descrA, nnzA, csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB, descrD, nnzD, csrSortedRowPtrD, csrSortedColIndD, descrC, csrSortedRowPtrC, nnzTotalDevHostPtr, info, pBuffer);
}

cusparseStatus_t cusparseScsrgemm2(cusparseHandle_t         handle,
                                   int                      m,
                                   int                      n,
                                   int                      k,
                                   const float*             alpha,
                                   const cusparseMatDescr_t descrA,
                                   int                      nnzA,
                                   const float*             csrSortedValA,
                                   const int*               csrSortedRowPtrA,
                                   const int*               csrSortedColIndA,
                                   const cusparseMatDescr_t descrB,
                                   int                      nnzB,
                                   const float*             csrSortedValB,
                                   const int*               csrSortedRowPtrB,
                                   const int*               csrSortedColIndB,
                                   const float*             beta,
                                   const cusparseMatDescr_t descrD,
                                   int                      nnzD,
                                   const float*             csrSortedValD,
                                   const int*               csrSortedRowPtrD,
                                   const int*               csrSortedColIndD,
                                   const cusparseMatDescr_t descrC,
                                   float*                   csrSortedValC,
                                   const int*               csrSortedRowPtrC,
                                   int*                     csrSortedColIndC,
                                   const csrgemm2Info_t     info,
                                   void*                    pBuffer) {
  return musasparseScsrgemm2(handle, m, n, k, alpha, descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, beta, descrD, nnzD, csrSortedValD, csrSortedRowPtrD, csrSortedColIndD, descrC, csrSortedValC, csrSortedRowPtrC, csrSortedColIndC, info, pBuffer);
}

cusparseStatus_t cusparseDcsrgemm2(cusparseHandle_t         handle,
                                   int                      m,
                                   int                      n,
                                   int                      k,
                                   const double*            alpha,
                                   const cusparseMatDescr_t descrA,
                                   int                      nnzA,
                                   const double*            csrSortedValA,
                                   const int*               csrSortedRowPtrA,
                                   const int*               csrSortedColIndA,
                                   const cusparseMatDescr_t descrB,
                                   int                      nnzB,
                                   const double*            csrSortedValB,
                                   const int*               csrSortedRowPtrB,
                                   const int*               csrSortedColIndB,
                                   const double*            beta,
                                   const cusparseMatDescr_t descrD,
                                   int                      nnzD,
                                   const double*            csrSortedValD,
                                   const int*               csrSortedRowPtrD,
                                   const int*               csrSortedColIndD,
                                   const cusparseMatDescr_t descrC,
                                   double*                  csrSortedValC,
                                   const int*               csrSortedRowPtrC,
                                   int*                     csrSortedColIndC,
                                   const csrgemm2Info_t     info,
                                   void*                    pBuffer) {
  return musasparseDcsrgemm2(handle, m, n, k, alpha, descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, beta, descrD, nnzD, csrSortedValD, csrSortedRowPtrD, csrSortedColIndD, descrC, csrSortedValC, csrSortedRowPtrC, csrSortedColIndC, info, pBuffer);
}

cusparseStatus_t cusparseCcsrgemm2(cusparseHandle_t         handle,
                                  int                      m,
                                  int                      n,
                                  int                      k,
                                  const cuComplex*         alpha,
                                  const cusparseMatDescr_t descrA,
                                  int                      nnzA,
                                  const cuComplex*         csrSortedValA,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  const cusparseMatDescr_t descrB,
                                  int                      nnzB,
                                  const cuComplex*         csrSortedValB,
                                  const int*               csrSortedRowPtrB,
                                  const int*               csrSortedColIndB,
                                  const cuComplex*         beta,
                                  const cusparseMatDescr_t descrD,
                                  int                      nnzD,
                                  const cuComplex*         csrSortedValD,
                                  const int*               csrSortedRowPtrD,
                                  const int*               csrSortedColIndD,
                                  const cusparseMatDescr_t descrC,
                                  cuComplex*               csrSortedValC,
                                  const int*               csrSortedRowPtrC,
                                  int*                     csrSortedColIndC,
                                  const csrgemm2Info_t     info,
                                  void*                    pBuffer) {
  return musasparseCcsrgemm2(handle, m, n, k, reinterpret_cast<const musaComplex*>(alpha), descrA, nnzA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, reinterpret_cast<const musaComplex*>(csrSortedValB), csrSortedRowPtrB, csrSortedColIndB, reinterpret_cast<const musaComplex*>(beta), descrD, nnzD, reinterpret_cast<const musaComplex*>(csrSortedValD), csrSortedRowPtrD, csrSortedColIndD, descrC, reinterpret_cast<musaComplex*>(csrSortedValC), csrSortedRowPtrC, csrSortedColIndC, info, pBuffer);
}

cusparseStatus_t cusparseZcsrgemm2(cusparseHandle_t         handle,
                                   int                      m,
                                   int                      n,
                                   int                      k,
                                   const cuDoubleComplex*   alpha,
                                   const cusparseMatDescr_t descrA,
                                   int                      nnzA,
                                   const cuDoubleComplex*   csrSortedValA,
                                   const int*               csrSortedRowPtrA,
                                   const int*               csrSortedColIndA,
                                   const cusparseMatDescr_t descrB,
                                   int                      nnzB,
                                   const cuDoubleComplex*   csrSortedValB,
                                   const int*               csrSortedRowPtrB,
                                   const int*               csrSortedColIndB,
                                   const cuDoubleComplex*   beta,
                                   const cusparseMatDescr_t descrD,
                                   int                      nnzD,
                                   const cuDoubleComplex*   csrSortedValD,
                                   const int*               csrSortedRowPtrD,
                                   const int*               csrSortedColIndD,
                                   const cusparseMatDescr_t descrC,
                                   cuDoubleComplex*         csrSortedValC,
                                   const int*               csrSortedRowPtrC,
                                   int*                     csrSortedColIndC,
                                   const csrgemm2Info_t     info,
                                   void*                    pBuffer) {
  return musasparseZcsrgemm2(handle, m, n, k, reinterpret_cast<const musaDoubleComplex*>(alpha), descrA, nnzA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, descrB, nnzB, reinterpret_cast<const musaDoubleComplex*>(csrSortedValB), csrSortedRowPtrB, csrSortedColIndB, reinterpret_cast<const musaDoubleComplex*>(beta), descrD, nnzD, reinterpret_cast<const musaDoubleComplex*>(csrSortedValD), csrSortedRowPtrD, csrSortedColIndD, descrC, reinterpret_cast<musaDoubleComplex*>(csrSortedValC), csrSortedRowPtrC, csrSortedColIndC, info, pBuffer);
}

// cuSPARSE Format Convrsion
cusparseStatus_t cusparseXcoo2csr(cusparseHandle_t    handle,
                                  const int*          cooRowInd,
                                  int                 nnz,
                                  int                 m,
                                  int*                csrSortedRowPtr,
                                  cusparseIndexBase_t idxBase) {
  return musasparseXcoo2csr(handle, cooRowInd, nnz, m, csrSortedRowPtr, idxBase);
}

cusparseStatus_t cusparseScsc2dense(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const float*             cscSortedValA,
                                    const int*               cscSortedRowIndA,
                                    const int*               cscSortedColPtrA,
                                    float*                   A,
                                    int                      lda) {
  return musasparseScsc2dense(handle, m, n, descrA, cscSortedValA, cscSortedRowIndA, cscSortedColPtrA, A, lda);
}

cusparseStatus_t cusparseDcsc2dense(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const double*            cscSortedValA,
                                    const int*               cscSortedRowIndA,
                                    const int*               cscSortedColPtrA,
                                    double*                  A,
                                    int                      lda) {
  return musasparseDcsc2dense(handle, m, n, descrA, cscSortedValA, cscSortedRowIndA, cscSortedColPtrA, A, lda);
}

cusparseStatus_t cusparseCcsc2dense(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const cuComplex*         cscSortedValA,
                                    const int*               cscSortedRowIndA,
                                    const int*               cscSortedColPtrA,
                                    cuComplex*               A,
                                    int                      lda) {
  return musasparseCcsc2dense(handle, m, n, descrA, reinterpret_cast<const musaComplex*>(cscSortedValA), cscSortedRowIndA, cscSortedColPtrA, reinterpret_cast<musaComplex*>(A), lda);
}

cusparseStatus_t cusparseZcsc2dense(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const cuDoubleComplex*   cscSortedValA,
                                    const int*               cscSortedRowIndA,
                                    const int*               cscSortedColPtrA,
                                    cuDoubleComplex*         A,
                                    int                      lda) {
  return musasparseZcsc2dense(handle, m, n, descrA, reinterpret_cast<const musaDoubleComplex*>(cscSortedValA), cscSortedRowIndA, cscSortedColPtrA, reinterpret_cast<musaDoubleComplex*>(A), lda);
}

cusparseStatus_t cusparseXcsr2coo(cusparseHandle_t    handle,
                                  const int*          csrSortedRowPtr,
                                  int                 nnz,
                                  int                 m,
                                  int*                cooRowInd,
                                  cusparseIndexBase_t idxBase) {
  return musasparseXcsr2coo(handle, csrSortedRowPtr, nnz, m, cooRowInd, idxBase);
}

cusparseStatus_t cusparseScsr2csc(cusparseHandle_t    handle,
                                  int                 m,
                                  int                 n,
                                  int                 nnz,
                                  const float*        csrSortedVal,
                                  const int*          csrSortedRowPtr,
                                  const int*          csrSortedColInd,
                                  float*              cscSortedVal,
                                  int*                cscSortedRowInd,
                                  int*                cscSortedColPtr,
                                  cusparseAction_t    copyValues,
                                  cusparseIndexBase_t idxBase) {
  return musasparseScsr2csc(handle, m, n, nnz, csrSortedVal, csrSortedRowPtr, csrSortedColInd, cscSortedVal, cscSortedRowInd, cscSortedColPtr, copyValues, idxBase);
}

cusparseStatus_t cusparseDcsr2csc(cusparseHandle_t    handle,
                                  int                 m,
                                  int                 n,
                                  int                 nnz,
                                  const double*       csrSortedVal,
                                  const int*          csrSortedRowPtr,
                                  const int*          csrSortedColInd,
                                  double*             cscSortedVal,
                                  int*                cscSortedRowInd,
                                  int*                cscSortedColPtr,
                                  cusparseAction_t    copyValues,
                                  cusparseIndexBase_t idxBase) {
  return musasparseDcsr2csc(handle, m, n, nnz, csrSortedVal, csrSortedRowPtr, csrSortedColInd, cscSortedVal, cscSortedRowInd, cscSortedColPtr, copyValues, idxBase);
}

cusparseStatus_t cusparseCcsr2csc(cusparseHandle_t    handle,
                                  int                 m,
                                  int                 n,
                                  int                 nnz,
                                  const cuComplex*    csrSortedVal,
                                  const int*          csrSortedRowPtr,
                                  const int*          csrSortedColInd,
                                  cuComplex*          cscSortedVal,
                                  int*                cscSortedRowInd,
                                  int*                cscSortedColPtr,
                                  cusparseAction_t    copyValues,
                                  cusparseIndexBase_t idxBase) {
  return musasparseCcsr2csc(handle, m, n, nnz, reinterpret_cast<const musaComplex*>(csrSortedVal), csrSortedRowPtr, csrSortedColInd, reinterpret_cast<musaComplex*>(cscSortedVal), cscSortedRowInd, cscSortedColPtr, copyValues, idxBase);
}

cusparseStatus_t cusparseZcsr2csc(cusparseHandle_t       handle,
                                  int                    m,
                                  int                    n,
                                  int                    nnz,
                                  const cuDoubleComplex* csrSortedVal,
                                  const int*             csrSortedRowPtr,
                                  const int*             csrSortedColInd,
                                  cuDoubleComplex*       cscSortedVal,
                                  int*                   cscSortedRowInd,
                                  int*                   cscSortedColPtr,
                                  cusparseAction_t       copyValues,
                                  cusparseIndexBase_t    idxBase) {
  return musasparseZcsr2csc(handle, m, n, nnz, reinterpret_cast<const musaDoubleComplex*>(csrSortedVal), csrSortedRowPtr, csrSortedColInd, reinterpret_cast<musaDoubleComplex*>(cscSortedVal), cscSortedRowInd, cscSortedColPtr, copyValues, idxBase);
}


cusparseStatus_t cusparseScsr2dense(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const float*             csrSortedValA,
                                    const int*               csrSortedRowPtrA,
                                    const int*               csrSortedColIndA,
                                    float*                   A,
                                    int                      lda) {
  return musasparseScsr2dense(handle, m, n, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, A, lda);
}

cusparseStatus_t cusparseDcsr2dense(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const double*            csrSortedValA,
                                    const int*               csrSortedRowPtrA,
                                    const int*               csrSortedColIndA,
                                    double*                  A,
                                    int                      lda) {
  return musasparseDcsr2dense(handle, m, n, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, A, lda);
}

cusparseStatus_t cusparseCcsr2dense(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const cuComplex*         csrSortedValA,
                                    const int*               csrSortedRowPtrA,
                                    const int*               csrSortedColIndA,
                                    cuComplex*               A,
                                    int                      lda) {
  return musasparseCcsr2dense(handle, m, n, descrA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<musaComplex*>(A), lda);
}

cusparseStatus_t cusparseZcsr2dense(cusparseHandle_t         handle,
                                 int                      m,
                                 int                      n,
                                 const cusparseMatDescr_t descrA,
                                 const cuDoubleComplex*   csrSortedValA,
                                 const int*               csrSortedRowPtrA,
                                 const int*               csrSortedColIndA,
                                 cuDoubleComplex*         A,
                                 int                      lda) {
  return musasparseZcsr2dense(handle, m, n, descrA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, reinterpret_cast<musaDoubleComplex*>(A), lda);
}

cusparseStatus_t cusparseSdense2csc(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const float*             A,
                                    int                      lda,
                                    const int*               nnzPerCol,
                                    float*                   cscSortedValA,
                                    int*                     cscSortedRowIndA,
                                    int*                     cscSortedColPtrA) {
  return musasparseSdense2csc(handle, m, n, descrA, A, lda, nnzPerCol, cscSortedValA, cscSortedRowIndA, cscSortedColPtrA);
}

cusparseStatus_t cusparseDdense2csc(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const double*            A,
                                    int                      lda,
                                    const int*               nnzPerCol,
                                    double*                  cscSortedValA,
                                    int*                     cscSortedRowIndA,
                                    int*                     cscSortedColPtrA) {
  return musasparseDdense2csc(handle, m, n, descrA, A, lda, nnzPerCol, cscSortedValA, cscSortedRowIndA, cscSortedColPtrA);
}

cusparseStatus_t cusparseCdense2csc(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const cuComplex*         A,
                                    int                      lda,
                                    const int*               nnzPerCol,
                                    cuComplex*               cscSortedValA,
                                    int*                     cscSortedRowIndA,
                                    int*                     cscSortedColPtrA) {
  return musasparseCdense2csc(handle, m, n, descrA, reinterpret_cast<const musaComplex*>(A), lda, nnzPerCol, reinterpret_cast<musaComplex*>(cscSortedValA), cscSortedRowIndA, cscSortedColPtrA);
}

cusparseStatus_t cusparseZdense2csc(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const cuDoubleComplex*   A,
                                    int                      lda,
                                    const int*               nnzPerCol,
                                    cuDoubleComplex*         cscSortedValA,
                                    int*                     cscSortedRowIndA,
                                    int*                     cscSortedColPtrA) {
  return musasparseZdense2csc(handle, m, n, descrA, reinterpret_cast<const musaDoubleComplex*>(A), lda, nnzPerCol, reinterpret_cast<musaDoubleComplex*>(cscSortedValA), cscSortedRowIndA, cscSortedColPtrA);
}

cusparseStatus_t cusparseSdense2csr(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const float*             A,
                                    int                      lda,
                                    const int*               nnzPerRow,
                                    float*                   csrSortedValA,
                                    int*                     csrSortedRowPtrA,
                                    int*                     csrSortedColIndA) {
  return musasparseSdense2csr(handle, m, n, descrA, A, lda, nnzPerRow, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA);
}

cusparseStatus_t cusparseDdense2csr(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const double*            A,
                                    int                      lda,
                                    const int*               nnzPerRow,
                                    double*                  csrSortedValA,
                                    int*                     csrSortedRowPtrA,
                                    int*                     csrSortedColIndA) {
  return musasparseDdense2csr(handle, m, n, descrA, A, lda, nnzPerRow, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA);
}

cusparseStatus_t cusparseCdense2csr(cusparseHandle_t           handle,
                                      int                      m,
                                      int                      n,
                                      const cusparseMatDescr_t descrA,
                                      const cuComplex*         A,
                                      int                      lda,
                                      const int*               nnzPerRow,
                                      cuComplex*               csrSortedValA,
                                      int*                     csrSortedRowPtrA,
                                      int*                     csrSortedColIndA) {
  return musasparseCdense2csr(handle, m, n, descrA, reinterpret_cast<const musaComplex*>(A), lda, nnzPerRow, reinterpret_cast<musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA);
}

cusparseStatus_t cusparseZdense2csr(cusparseHandle_t         handle,
                                    int                      m,
                                    int                      n,
                                    const cusparseMatDescr_t descrA,
                                    const cuDoubleComplex*   A,
                                    int                      lda,
                                    const int*               nnzPerRow,
                                    cuDoubleComplex*         csrSortedValA,
                                    int*                     csrSortedRowPtrA,
                                    int*                     csrSortedColIndA) {
  return musasparseZdense2csr(handle, m, n, descrA, reinterpret_cast<const musaDoubleComplex*>(A), lda, nnzPerRow, reinterpret_cast<musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA);
}

cusparseStatus_t cusparseSnnz(cusparseHandle_t         handle,
                              cusparseDirection_t      dirA,
                              int                      m,
                              int                      n,
                              const cusparseMatDescr_t descrA,
                              const float*             A,
                              int                      lda,
                              int*                     nnzPerRowCol,
                              int*                     nnzTotalDevHostPtr) {
  return musasparseSnnz(handle, dirA, m, n, descrA, A, lda, nnzPerRowCol, nnzTotalDevHostPtr);
}

cusparseStatus_t cusparseDnnz(cusparseHandle_t         handle,
                              cusparseDirection_t      dirA,
                              int                      m,
                              int                      n,
                              const cusparseMatDescr_t descrA,
                              const double*            A,
                              int                      lda,
                              int*                     nnzPerRowCol,
                              int*                     nnzTotalDevHostPtr) {
  return musasparseDnnz(handle, dirA, m, n, descrA, A, lda, nnzPerRowCol, nnzTotalDevHostPtr);
}

cusparseStatus_t cusparseCnnz(cusparseHandle_t         handle,
                              cusparseDirection_t      dirA,
                              int                      m,
                              int                      n,
                              const cusparseMatDescr_t descrA,
                              const cuComplex*         A,
                              int                      lda,
                              int*                     nnzPerRowCol,
                              int*                     nnzTotalDevHostPtr) {
  return musasparseCnnz(handle, dirA, m, n, descrA, reinterpret_cast<const musaComplex*>(A), lda, nnzPerRowCol, nnzTotalDevHostPtr);
}

cusparseStatus_t cusparseZnnz(cusparseHandle_t         handle,
                              cusparseDirection_t      dirA,
                              int                      m,
                              int                      n,
                              const cusparseMatDescr_t descrA,
                              const cuDoubleComplex*   A,
                              int                      lda,
                              int*                     nnzPerRowCol,
                              int*                     nnzTotalDevHostPtr) {
  return musasparseZnnz(handle, dirA, m, n, descrA, reinterpret_cast<const musaDoubleComplex*>(A), lda, nnzPerRowCol, nnzTotalDevHostPtr);
}

cusparseStatus_t cusparseCreateIdentityPermutation(cusparseHandle_t handle,
                                                   int              n,
                                                   int*             p) {
  return musasparseCreateIdentityPermutation(handle, n, p);
}

cusparseStatus_t cusparseXcoosort_bufferSizeExt(cusparseHandle_t handle,
                                                int              m,
                                                int              n,
                                                int              nnz,
                                                const int*       cooRowsA,
                                                const int*       cooColsA,
                                                size_t*          pBufferSizeInBytes) {
  return musasparseXcoosort_bufferSizeExt(handle, m, n, nnz, cooRowsA, cooColsA, pBufferSizeInBytes);
}

cusparseStatus_t cusparseXcoosortByRow(cusparseHandle_t handle,
                                       int              m,
                                       int              n,
                                       int              nnz,
                                       int*             cooRowsA,
                                       int*             cooColsA,
                                       int*             P,
                                       void*            pBuffer) {
  return musasparseXcoosortByRow(handle, m, n, nnz, cooRowsA, cooColsA, P, pBuffer);
}

cusparseStatus_t cusparseXcoosortByColumn(cusparseHandle_t handle,
                                          int              m,
                                          int              n,
                                          int              nnz,
                                          int*             cooRowsA,
                                          int*             cooColsA,
                                          int*             P,
                                          void*            pBuffer) {
  return musasparseXcoosortByColumn(handle, m, n, nnz, cooRowsA, cooColsA, P, pBuffer);
}

cusparseStatus_t cusparseXcsrsort_bufferSizeExt(cusparseHandle_t handle,
                                                int              m,
                                                int              n,
                                                int              nnz,
                                                const int*       csrRowPtrA,
                                                const int*       csrColIndA,
                                                size_t*          pBufferSizeInBytes) {
  return musasparseXcsrsort_bufferSizeExt(handle, m, n, nnz, csrRowPtrA, csrColIndA, pBufferSizeInBytes);
}

cusparseStatus_t cusparseXcsrsort(cusparseHandle_t         handle,
                                  int                      m,
                                  int                      n,
                                  int                      nnz,
                                  const cusparseMatDescr_t descrA,
                                  const int*               csrRowPtrA,
                                  int*                     csrColIndA,
                                  int*                     P,
                                  void*                    pBuffer) {
  return musasparseXcsrsort(handle, m, n, nnz, descrA, csrRowPtrA, csrColIndA, P, pBuffer);
}

cusparseStatus_t cusparseXcscsort_bufferSizeExt(cusparseHandle_t handle,
                                                int              m,
                                                int              n,
                                                int              nnz,
                                                const int*       cscColPtrA,
                                                const int*       cscRowIndA,
                                                size_t*          pBufferSizeInBytes) {
  return musasparseXcscsort_bufferSizeExt(handle, m, n, nnz, cscColPtrA, cscRowIndA, pBufferSizeInBytes);
}

cusparseStatus_t cusparseXcscsort(cusparseHandle_t         handle,
                                  int                      m,
                                  int                      n,
                                  int                      nnz,
                                  const cusparseMatDescr_t descrA,
                                  const int*               cscColPtrA,
                                  int*                     cscRowIndA,
                                  int*                     P,
                                  void*                    pBuffer) {
  return musasparseXcscsort(handle, m, n, nnz, descrA, cscColPtrA, cscRowIndA, P, pBuffer);
}

// cuSPARSE PRECONDITIONERS

cusparseStatus_t cusparseCreateCsrilu02Info(csrilu02Info_t* info) {
  return musasparseCreateCsrilu02Info(info);
}

cusparseStatus_t cusparseDestroyCsrilu02Info(csrilu02Info_t info) {
  return musasparseDestroyCsrilu02Info(info);
}

cusparseStatus_t cusparseCreateBsrilu02Info(bsrilu02Info_t* info) {
#if MUSA_VERSION >= 309
  return musasparseCreateBsrilu02Info(info);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDestroyBsrilu02Info(bsrilu02Info_t info) {
#if MUSA_VERSION >= 309
  return musasparseDestroyBsrilu02Info(info);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCreateCsric02Info(csric02Info_t* info) {
  return musasparseCreateCsric02Info(info);
}

cusparseStatus_t cusparseDestroyCsric02Info(csric02Info_t info) {
  return musasparseDestroyCsric02Info(info);
}

cusparseStatus_t cusparseCreateBsric02Info(bsric02Info_t* info) {
#if MUSA_VERSION >= 308
  return musasparseCreateBsric02Info(info);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDestroyBsric02Info(bsric02Info_t info) {
#if MUSA_VERSION >= 308
  return musasparseDestroyBsric02Info(info);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseScsrilu02_numericBoost(cusparseHandle_t handle,
                                                csrilu02Info_t   info,
                                                int              enable_boost,
                                                double*          tol,
                                                float*           boost_val) {
#if MUSA_VERSION >= 400
  return musasparseScsrilu02_numericBoost(handle, info, enable_boost, tol, boost_val);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDcsrilu02_numericBoost(cusparseHandle_t handle,
                                                csrilu02Info_t   info,
                                                int              enable_boost,
                                                double*          tol,
                                                double*          boost_val) {
#if MUSA_VERSION >= 400
  return musasparseDcsrilu02_numericBoost(handle, info, enable_boost, tol, boost_val);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCcsrilu02_numericBoost(cusparseHandle_t handle,
                                                csrilu02Info_t   info,
                                                int              enable_boost,
                                                double*          tol,
                                                cuComplex*       boost_val) {
#if MUSA_VERSION >= 400
  return musasparseCcsrilu02_numericBoost(handle, info, enable_boost, tol, reinterpret_cast<musaComplex*>(boost_val));
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseZcsrilu02_numericBoost(cusparseHandle_t handle,
                                                csrilu02Info_t   info,
                                                int              enable_boost,
                                                double*          tol,
                                                cuDoubleComplex* boost_val) {
#if MUSA_VERSION >= 400
  return musasparseZcsrilu02_numericBoost(handle, info, enable_boost, tol, reinterpret_cast<musaDoubleComplex*>(boost_val));
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseXcsrilu02_zeroPivot(cusparseHandle_t handle,
                                             csrilu02Info_t   info,
                                             int*             position) {
  return musasparseXcsrilu02_zeroPivot(handle, info, position);
}

cusparseStatus_t cusparseScsrilu02_bufferSize(cusparseHandle_t         handle,
                                              int                      m,
                                              int                      nnz,
                                              const cusparseMatDescr_t descrA,
                                              float*                   csrSortedValA,
                                              const int*               csrSortedRowPtrA,
                                              const int*               csrSortedColIndA,
                                              csrilu02Info_t           info,
                                              int*                     pBufferSizeInBytes) {
  return musasparseScsrilu02_bufferSize(handle, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseDcsrilu02_bufferSize(cusparseHandle_t         handle,
                                              int                      m,
                                              int                      nnz,
                                              const cusparseMatDescr_t descrA,
                                              double*                  csrSortedValA,
                                              const int*               csrSortedRowPtrA,
                                              const int*               csrSortedColIndA,
                                              csrilu02Info_t           info,
                                              int*                     pBufferSizeInBytes) {
  return musasparseDcsrilu02_bufferSize(handle, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseCcsrilu02_bufferSize(cusparseHandle_t         handle,
                                              int                      m,
                                              int                      nnz,
                                              const cusparseMatDescr_t descrA,
                                              cuComplex*               csrSortedValA,
                                              const int*               csrSortedRowPtrA,
                                              const int*               csrSortedColIndA,
                                              csrilu02Info_t           info,
                                              int*                     pBufferSizeInBytes) {
  return musasparseCcsrilu02_bufferSize(handle, m, nnz, descrA, reinterpret_cast<musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseZcsrilu02_bufferSize(cusparseHandle_t         handle,
                                              int                      m,
                                              int                      nnz,
                                              const cusparseMatDescr_t descrA,
                                              cuDoubleComplex*         csrSortedValA,
                                              const int*               csrSortedRowPtrA,
                                              const int*               csrSortedColIndA,
                                              csrilu02Info_t           info,
                                              int*                     pBufferSizeInBytes) {
  return musasparseZcsrilu02_bufferSize(handle, m, nnz, descrA, reinterpret_cast<musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseScsrilu02_analysis(cusparseHandle_t         handle,
                                            int                      m,
                                            int                      nnz,
                                            const cusparseMatDescr_t descrA,
                                            const float*             csrSortedValA,
                                            const int*               csrSortedRowPtrA,
                                            const int*               csrSortedColIndA,
                                            csrilu02Info_t           info,
                                            cusparseSolvePolicy_t    policy,
                                            void*                    pBuffer) {
  return musasparseScsrilu02_analysis(handle, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseDcsrilu02_analysis(cusparseHandle_t         handle,
                                            int                      m,
                                            int                      nnz,
                                            const cusparseMatDescr_t descrA,
                                            const double*            csrSortedValA,
                                            const int*               csrSortedRowPtrA,
                                            const int*               csrSortedColIndA,
                                            csrilu02Info_t           info,
                                            cusparseSolvePolicy_t    policy,
                                            void*                    pBuffer) {
  return musasparseDcsrilu02_analysis(handle, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseCcsrilu02_analysis(cusparseHandle_t         handle,
                                            int                      m,
                                            int                      nnz,
                                            const cusparseMatDescr_t descrA,
                                            const cuComplex*         csrSortedValA,
                                            const int*               csrSortedRowPtrA,
                                            const int*               csrSortedColIndA,
                                            csrilu02Info_t           info,
                                            cusparseSolvePolicy_t    policy,
                                            void*                    pBuffer) {
  return musasparseCcsrilu02_analysis(handle, m, nnz, descrA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseZcsrilu02_analysis(cusparseHandle_t         handle,
                                            int                      m,
                                            int                      nnz,
                                            const cusparseMatDescr_t descrA,
                                            const cuDoubleComplex*   csrSortedValA,
                                            const int*               csrSortedRowPtrA,
                                            const int*               csrSortedColIndA,
                                            csrilu02Info_t           info,
                                            cusparseSolvePolicy_t    policy,
                                            void*                    pBuffer) {
  return musasparseZcsrilu02_analysis(handle, m, nnz, descrA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseScsrilu02(cusparseHandle_t         handle,
                                   int                      m,
                                   int                      nnz,
                                   const cusparseMatDescr_t descrA,
                                   float*                   csrSortedValA_valM,
                                   const int*            csrSortedRowPtrA,
                                   const int*            csrSortedColIndA,
                                   csrilu02Info_t        info,
                                   cusparseSolvePolicy_t policy,
                                   void*                 pBuffer) {
  return musasparseScsrilu02(handle, m, nnz, descrA, csrSortedValA_valM, csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseDcsrilu02(cusparseHandle_t         handle,
                                   int                      m,
                                   int                      nnz,
                                   const cusparseMatDescr_t descrA,
                                   double*                  csrSortedValA_valM,
                                   const int*            csrSortedRowPtrA,
                                   const int*            csrSortedColIndA,
                                   csrilu02Info_t        info,
                                   cusparseSolvePolicy_t policy,
                                   void*                 pBuffer) {
  return musasparseDcsrilu02(handle, m, nnz, descrA, csrSortedValA_valM, csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseCcsrilu02(cusparseHandle_t         handle,
                                   int                      m,
                                   int                      nnz,
                                   const cusparseMatDescr_t descrA,
                                   cuComplex*               csrSortedValA_valM,
                                   const int*            csrSortedRowPtrA,
                                   const int*            csrSortedColIndA,
                                   csrilu02Info_t        info,
                                   cusparseSolvePolicy_t policy,
                                   void*                 pBuffer) {
  return musasparseCcsrilu02(handle, m, nnz, descrA, reinterpret_cast<musaComplex*>(csrSortedValA_valM), csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseZcsrilu02(cusparseHandle_t         handle,
                                   int                      m,
                                   int                      nnz,
                                   const cusparseMatDescr_t descrA,
                                   cuDoubleComplex*         csrSortedValA_valM,
                                   const int*            csrSortedRowPtrA,
                                   const int*            csrSortedColIndA,
                                   csrilu02Info_t        info,
                                   cusparseSolvePolicy_t policy,
                                   void*                 pBuffer) {
  return musasparseZcsrilu02(handle, m, nnz, descrA, reinterpret_cast<musaDoubleComplex*>(csrSortedValA_valM), csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseSbsrilu02_numericBoost(cusparseHandle_t handle,
                                                bsrilu02Info_t   info,
                                                int              enable_boost,
                                                double*          tol,
                                                float*           boost_val) {
#if MUSA_VERSION >= 309
  return musasparseSbsrilu02_numericBoost(handle, info, enable_boost, tol, boost_val);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDbsrilu02_numericBoost(cusparseHandle_t handle,
                                                bsrilu02Info_t   info,
                                                int              enable_boost,
                                                double*          tol,
                                                double*          boost_val) {
#if MUSA_VERSION >= 309
  return musasparseDbsrilu02_numericBoost(handle, info, enable_boost, tol, boost_val);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCbsrilu02_numericBoost(cusparseHandle_t handle,
                                                bsrilu02Info_t   info,
                                                int              enable_boost,
                                                double*          tol,
                                                cuComplex*       boost_val) {
#if MUSA_VERSION >= 309
  return musasparseCbsrilu02_numericBoost(handle, info, enable_boost, tol, reinterpret_cast<musaComplex*>(boost_val));
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseZbsrilu02_numericBoost(cusparseHandle_t handle,
                                                bsrilu02Info_t   info,
                                                int              enable_boost,
                                                double*          tol,
                                                cuDoubleComplex* boost_val) {
#if MUSA_VERSION >= 309
  return musasparseZbsrilu02_numericBoost(handle, info, enable_boost, tol, reinterpret_cast<musaDoubleComplex*>(boost_val));
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseXbsrilu02_zeroPivot(cusparseHandle_t handle,
                                             bsrilu02Info_t   info,
                                             int*             position) {
#if MUSA_VERSION >= 309
  return musasparseXbsrilu02_zeroPivot(handle, info, position);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSbsrilu02_bufferSize(cusparseHandle_t         handle,
                                              cusparseDirection_t      dirA,
                                              int                      mb,
                                              int                      nnzb,
                                              const cusparseMatDescr_t descrA,
                                              float*                   bsrSortedVal,
                                              const int*               bsrSortedRowPtr,
                                              const int*               bsrSortedColInd,
                                              int                      blockDim,
                                              bsrilu02Info_t           info,
                                              int*                     pBufferSizeInBytes) {
#if MUSA_VERSION >= 309
  return musasparseSbsrilu02_bufferSize(handle, dirA, mb, nnzb, descrA, bsrSortedVal, bsrSortedRowPtr, bsrSortedColInd, blockDim, info, pBufferSizeInBytes);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDbsrilu02_bufferSize(cusparseHandle_t         handle,
                                              cusparseDirection_t      dirA,
                                              int                      mb,
                                              int                      nnzb,
                                              const cusparseMatDescr_t descrA,
                                              double*                  bsrSortedVal,
                                              const int*               bsrSortedRowPtr,
                                              const int*               bsrSortedColInd,
                                              int                      blockDim,
                                              bsrilu02Info_t           info,
                                              int*                     pBufferSizeInBytes) {
#if MUSA_VERSION >= 309
  return musasparseDbsrilu02_bufferSize(handle, dirA, mb, nnzb, descrA, bsrSortedVal, bsrSortedRowPtr, bsrSortedColInd, blockDim, info, pBufferSizeInBytes);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCbsrilu02_bufferSize(cusparseHandle_t         handle,
                                              cusparseDirection_t      dirA,
                                              int                      mb,
                                              int                      nnzb,
                                              const cusparseMatDescr_t descrA,
                                              cuComplex*               bsrSortedVal,
                                              const int*               bsrSortedRowPtr,
                                              const int*               bsrSortedColInd,
                                              int                      blockDim,
                                              bsrilu02Info_t           info,
                                              int*                     pBufferSizeInBytes) {
#if MUSA_VERSION >= 309
  return musasparseCbsrilu02_bufferSize(handle, dirA, mb, nnzb, descrA, reinterpret_cast<musaComplex*>(bsrSortedVal), bsrSortedRowPtr, bsrSortedColInd, blockDim, info, pBufferSizeInBytes);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseZbsrilu02_bufferSize(cusparseHandle_t         handle,
                                              cusparseDirection_t      dirA,
                                              int                      mb,
                                              int                      nnzb,
                                              const cusparseMatDescr_t descrA,
                                              cuDoubleComplex*         bsrSortedVal,
                                              const int*               bsrSortedRowPtr,
                                              const int*               bsrSortedColInd,
                                              int                      blockDim,
                                              bsrilu02Info_t           info,
                                              int*                     pBufferSizeInBytes) {
#if MUSA_VERSION >= 309
  return musasparseZbsrilu02_bufferSize(handle, dirA, mb, nnzb, descrA, reinterpret_cast<musaDoubleComplex*>(bsrSortedVal), bsrSortedRowPtr, bsrSortedColInd, blockDim, info, pBufferSizeInBytes);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSbsrilu02_analysis(cusparseHandle_t         handle,
                                            cusparseDirection_t      dirA,
                                            int                      mb,
                                            int                      nnzb,
                                            const cusparseMatDescr_t descrA,
                                            float*                   bsrSortedVal,
                                            const int*               bsrSortedRowPtr,
                                            const int*               bsrSortedColInd,
                                            int                      blockDim,
                                            bsrilu02Info_t           info,
                                            cusparseSolvePolicy_t    policy,
                                            void*                    pBuffer) {
#if MUSA_VERSION >= 309
  return musasparseSbsrilu02_analysis(handle, dirA, mb, nnzb, descrA, bsrSortedVal, bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDbsrilu02_analysis(cusparseHandle_t         handle,
                                            cusparseDirection_t      dirA,
                                            int                      mb,
                                            int                      nnzb,
                                            const cusparseMatDescr_t descrA,
                                            double*                  bsrSortedVal,
                                            const int*               bsrSortedRowPtr,
                                            const int*               bsrSortedColInd,
                                            int                      blockDim,
                                            bsrilu02Info_t           info,
                                            cusparseSolvePolicy_t    policy,
                                            void*                    pBuffer) {
#if MUSA_VERSION >= 309
  return musasparseDbsrilu02_analysis(handle, dirA, mb, nnzb, descrA, bsrSortedVal, bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCbsrilu02_analysis(cusparseHandle_t         handle,
                                            cusparseDirection_t      dirA,
                                            int                      mb,
                                            int                      nnzb,
                                            const cusparseMatDescr_t descrA,
                                            cuComplex*               bsrSortedVal,
                                            const int*               bsrSortedRowPtr,
                                            const int*               bsrSortedColInd,
                                            int                      blockDim,
                                            bsrilu02Info_t           info,
                                            cusparseSolvePolicy_t    policy,
                                            void*                    pBuffer) {
#if MUSA_VERSION >= 309
  return musasparseCbsrilu02_analysis(handle, dirA, mb, nnzb, descrA, reinterpret_cast<musaComplex*>(bsrSortedVal), bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseZbsrilu02_analysis(cusparseHandle_t         handle,
                                            cusparseDirection_t      dirA,
                                            int                      mb,
                                            int                      nnzb,
                                            const cusparseMatDescr_t descrA,
                                            cuDoubleComplex*         bsrSortedVal,
                                            const int*               bsrSortedRowPtr,
                                            const int*               bsrSortedColInd,
                                            int                      blockDim,
                                            bsrilu02Info_t           info,
                                            cusparseSolvePolicy_t    policy,
                                            void*                    pBuffer) {
#if MUSA_VERSION >= 309
  return musasparseZbsrilu02_analysis(handle, dirA, mb, nnzb, descrA, reinterpret_cast<musaDoubleComplex*>(bsrSortedVal), bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSbsrilu02(cusparseHandle_t         handle,
                                   cusparseDirection_t      dirA,
                                   int                      mb,
                                   int                      nnzb,
                                   const cusparseMatDescr_t descrA,
                                   float*                   bsrSortedVal,
                                   const int*               bsrSortedRowPtr,
                                   const int*               bsrSortedColInd,
                                   int                      blockDim,
                                   bsrilu02Info_t           info,
                                   cusparseSolvePolicy_t    policy,
                                   void*                    pBuffer) {
#if MUSA_VERSION >= 309
  return musasparseSbsrilu02(handle, dirA, mb, nnzb, descrA, bsrSortedVal, bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDbsrilu02(cusparseHandle_t         handle,
                                   cusparseDirection_t      dirA,
                                   int                      mb,
                                   int                      nnzb,
                                   const cusparseMatDescr_t descrA,
                                   double*                  bsrSortedVal,
                                   const int*               bsrSortedRowPtr,
                                   const int*               bsrSortedColInd,
                                   int                      blockDim,
                                   bsrilu02Info_t           info,
                                   cusparseSolvePolicy_t    policy,
                                   void*                    pBuffer) {
#if MUSA_VERSION >= 309
  return musasparseDbsrilu02(handle, dirA, mb, nnzb, descrA, bsrSortedVal, bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCbsrilu02(cusparseHandle_t         handle,
                                   cusparseDirection_t      dirA,
                                   int                      mb,
                                   int                      nnzb,
                                   const cusparseMatDescr_t descrA,
                                   cuComplex*               bsrSortedVal,
                                   const int*               bsrSortedRowPtr,
                                   const int*               bsrSortedColInd,
                                   int                      blockDim,
                                   bsrilu02Info_t           info,
                                   cusparseSolvePolicy_t    policy,
                                   void*                    pBuffer) {
#if MUSA_VERSION >= 309
  return musasparseCbsrilu02(handle, dirA, mb, nnzb, descrA, reinterpret_cast<musaComplex*>(bsrSortedVal), bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseZbsrilu02(cusparseHandle_t         handle,
                                   cusparseDirection_t      dirA,
                                   int                      mb,
                                   int                      nnzb,
                                   const cusparseMatDescr_t descrA,
                                   cuDoubleComplex*         bsrSortedVal,
                                   const int*               bsrSortedRowPtr,
                                   const int*               bsrSortedColInd,
                                   int                      blockDim,
                                   bsrilu02Info_t           info,
                                   cusparseSolvePolicy_t    policy,
                                   void*                    pBuffer) {
#if MUSA_VERSION >= 309
  return musasparseZbsrilu02(handle, dirA, mb, nnzb, descrA, reinterpret_cast<musaDoubleComplex*>(bsrSortedVal), bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseXcsric02_zeroPivot(cusparseHandle_t handle,
                                            csric02Info_t    info,
                                            int*             position) {
  return musasparseXcsric02_zeroPivot(handle, info, position);
}

cusparseStatus_t cusparseScsric02_bufferSize(cusparseHandle_t         handle,
                                             int                      m,
                                             int                      nnz,
                                             const cusparseMatDescr_t descrA,
                                             float*                   csrSortedValA,
                                             const int*               csrSortedRowPtrA,
                                             const int*               csrSortedColIndA,
                                             csric02Info_t            info,
                                             int*                     pBufferSizeInBytes) {
  return musasparseScsric02_bufferSize(handle, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseDcsric02_bufferSize(cusparseHandle_t         handle,
                                             int                      m,
                                             int                      nnz,
                                             const cusparseMatDescr_t descrA,
                                             double*                  csrSortedValA,
                                             const int*               csrSortedRowPtrA,
                                             const int*               csrSortedColIndA,
                                             csric02Info_t            info,
                                             int*                     pBufferSizeInBytes) {
  return musasparseDcsric02_bufferSize(handle, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseCcsric02_bufferSize(cusparseHandle_t         handle,
                                             int                      m,
                                             int                      nnz,
                                             const cusparseMatDescr_t descrA,
                                             cuComplex*               csrSortedValA,
                                             const int*               csrSortedRowPtrA,
                                             const int*               csrSortedColIndA,
                                             csric02Info_t            info,
                                             int*                     pBufferSizeInBytes) {
  return musasparseCcsric02_bufferSize(handle, m, nnz, descrA, reinterpret_cast<musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseZcsric02_bufferSize(cusparseHandle_t         handle,
                                             int                      m,
                                             int                      nnz,
                                             const cusparseMatDescr_t descrA,
                                             cuDoubleComplex*         csrSortedValA,
                                             const int*               csrSortedRowPtrA,
                                             const int*               csrSortedColIndA,
                                             csric02Info_t            info,
                                             int*                     pBufferSizeInBytes) {
  return musasparseZcsric02_bufferSize(handle, m, nnz, descrA, reinterpret_cast<musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
}

cusparseStatus_t cusparseScsric02_analysis(cusparseHandle_t         handle,
                                           int                      m,
                                           int                      nnz,
                                           const cusparseMatDescr_t descrA,
                                           const float*             csrSortedValA,
                                           const int*               csrSortedRowPtrA,
                                           const int*               csrSortedColIndA,
                                           csric02Info_t            info,
                                           cusparseSolvePolicy_t    policy,
                                           void*                    pBuffer) {
  return musasparseScsric02_analysis(handle, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseDcsric02_analysis(cusparseHandle_t         handle,
                                           int                      m,
                                           int                      nnz,
                                           const cusparseMatDescr_t descrA,
                                           const double*            csrSortedValA,
                                           const int*               csrSortedRowPtrA,
                                           const int*               csrSortedColIndA,
                                           csric02Info_t            info,
                                           cusparseSolvePolicy_t    policy,
                                           void*                    pBuffer) {
  return musasparseDcsric02_analysis(handle, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseCcsric02_analysis(cusparseHandle_t         handle,
                                           int                      m,
                                           int                      nnz,
                                           const cusparseMatDescr_t descrA,
                                           const cuComplex*         csrSortedValA,
                                           const int*               csrSortedRowPtrA,
                                           const int*               csrSortedColIndA,
                                           csric02Info_t            info,
                                           cusparseSolvePolicy_t    policy,
                                           void*                    pBuffer) {
  return musasparseCcsric02_analysis(handle, m, nnz, descrA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseZcsric02_analysis(cusparseHandle_t         handle,
                                           int                      m,
                                           int                      nnz,
                                           const cusparseMatDescr_t descrA,
                                           const cuDoubleComplex*   csrSortedValA,
                                           const int*               csrSortedRowPtrA,
                                           const int*               csrSortedColIndA,
                                           csric02Info_t            info,
                                           cusparseSolvePolicy_t    policy,
                                           void*                    pBuffer) {
  return musasparseZcsric02_analysis(handle, m, nnz, descrA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseScsric02(cusparseHandle_t         handle,
                                  int                      m,
                                  int                      nnz,
                                  const cusparseMatDescr_t descrA,
                                  float*                   csrSortedValA_valM,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  csric02Info_t            info,
                                  cusparseSolvePolicy_t    policy,
                                  void*                    pBuffer) {
  return musasparseScsric02(handle, m, nnz, descrA, csrSortedValA_valM, csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseDcsric02(cusparseHandle_t         handle,
                                  int                      m,
                                  int                      nnz,
                                  const cusparseMatDescr_t descrA,
                                  double*                  csrSortedValA_valM,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  csric02Info_t            info,
                                  cusparseSolvePolicy_t    policy,
                                  void*                    pBuffer) {
  return musasparseDcsric02(handle, m, nnz, descrA, csrSortedValA_valM, csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseCcsric02(cusparseHandle_t         handle,
                                  int                      m,
                                  int                      nnz,
                                  const cusparseMatDescr_t descrA,
                                  cuComplex*               csrSortedValA_valM,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  csric02Info_t            info,
                                  cusparseSolvePolicy_t    policy,
                                  void*                    pBuffer) {
  return musasparseCcsric02(handle, m, nnz, descrA, reinterpret_cast<musaComplex*>(csrSortedValA_valM), csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseZcsric02(cusparseHandle_t         handle,
                                  int                      m,
                                  int                      nnz,
                                  const cusparseMatDescr_t descrA,
                                  cuDoubleComplex*         csrSortedValA_valM,
                                  const int*               csrSortedRowPtrA,
                                  const int*               csrSortedColIndA,
                                  csric02Info_t            info,
                                  cusparseSolvePolicy_t    policy,
                                  void*                    pBuffer) {
  return musasparseZcsric02(handle, m, nnz, descrA, reinterpret_cast<musaDoubleComplex*>(csrSortedValA_valM), csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
}

cusparseStatus_t cusparseXbsric02_zeroPivot(cusparseHandle_t handle,
                                            bsric02Info_t    info,
                                            int*             position) {
#if MUSA_VERSION >= 308
  return musasparseXbsric02_zeroPivot(handle, info, position);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSbsric02_bufferSize(cusparseHandle_t         handle,
                                             cusparseDirection_t      dirA,
                                             int                      mb,
                                             int                      nnzb,
                                             const cusparseMatDescr_t descrA,
                                             float*                   bsrSortedVal,
                                             const int*               bsrSortedRowPtr,
                                             const int*               bsrSortedColInd,
                                             int                      blockDim,
                                             bsric02Info_t            info,
                                             int*                     pBufferSizeInBytes) {
#if MUSA_VERSION >= 308
  return musasparseSbsric02_bufferSize(handle, dirA, mb, nnzb, descrA, bsrSortedVal, bsrSortedRowPtr, bsrSortedColInd, blockDim, info, pBufferSizeInBytes);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDbsric02_bufferSize(cusparseHandle_t         handle,
                                             cusparseDirection_t      dirA,
                                             int                      mb,
                                             int                      nnzb,
                                             const cusparseMatDescr_t descrA,
                                             double*                  bsrSortedVal,
                                             const int*               bsrSortedRowPtr,
                                             const int*               bsrSortedColInd,
                                             int                      blockDim,
                                             bsric02Info_t            info,
                                             int*                     pBufferSizeInBytes) {
#if MUSA_VERSION >= 308
  return musasparseDbsric02_bufferSize(handle, dirA, mb, nnzb, descrA, bsrSortedVal, bsrSortedRowPtr, bsrSortedColInd, blockDim, info, pBufferSizeInBytes);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCbsric02_bufferSize(cusparseHandle_t         handle,
                                             cusparseDirection_t      dirA,
                                             int                      mb,
                                             int                      nnzb,
                                             const cusparseMatDescr_t descrA,
                                             cuComplex*               bsrSortedVal,
                                             const int*               bsrSortedRowPtr,
                                             const int*               bsrSortedColInd,
                                             int                      blockDim,
                                             bsric02Info_t            info,
                                             int*                     pBufferSizeInBytes) {
#if MUSA_VERSION >= 308
  return musasparseCbsric02_bufferSize(handle, dirA, mb, nnzb, descrA, reinterpret_cast<musaComplex*>(bsrSortedVal), bsrSortedRowPtr, bsrSortedColInd, blockDim, info, pBufferSizeInBytes);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseZbsric02_bufferSize(cusparseHandle_t         handle,
                                             cusparseDirection_t      dirA,
                                             int                      mb,
                                             int                      nnzb,
                                             const cusparseMatDescr_t descrA,
                                             cuDoubleComplex*         bsrSortedVal,
                                             const int*               bsrSortedRowPtr,
                                             const int*               bsrSortedColInd,
                                             int                      blockDim,
                                             bsric02Info_t            info,
                                             int*                     pBufferSizeInBytes) {
#if MUSA_VERSION >= 308
  return musasparseZbsric02_bufferSize(handle, dirA, mb, nnzb, descrA, reinterpret_cast<musaDoubleComplex*>(bsrSortedVal), bsrSortedRowPtr, bsrSortedColInd, blockDim, info, pBufferSizeInBytes);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSbsric02_analysis(cusparseHandle_t         handle,
                                           cusparseDirection_t      dirA,
                                           int                      mb,
                                           int                      nnzb,
                                           const cusparseMatDescr_t descrA,
                                           const float*             bsrSortedVal,
                                           const int*               bsrSortedRowPtr,
                                           const int*               bsrSortedColInd,
                                           int                      blockDim,
                                           bsric02Info_t            info,
                                           cusparseSolvePolicy_t    policy,
                                           void*                    pInputBuffer) {
#if MUSA_VERSION >= 308
  return musasparseSbsric02_analysis(handle, dirA, mb, nnzb, descrA, bsrSortedVal, bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pInputBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDbsric02_analysis(cusparseHandle_t         handle,
                                           cusparseDirection_t      dirA,
                                           int                      mb,
                                           int                      nnzb,
                                           const cusparseMatDescr_t descrA,
                                           const double*            bsrSortedVal,
                                           const int*               bsrSortedRowPtr,
                                           const int*               bsrSortedColInd,
                                           int                      blockDim,
                                           bsric02Info_t            info,
                                           cusparseSolvePolicy_t    policy,
                                           void*                    pInputBuffer) {
#if MUSA_VERSION >= 308
  return musasparseDbsric02_analysis(handle, dirA, mb, nnzb, descrA, bsrSortedVal, bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pInputBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCbsric02_analysis(cusparseHandle_t         handle,
                                           cusparseDirection_t      dirA,
                                           int                      mb,
                                           int                      nnzb,
                                           const cusparseMatDescr_t descrA,
                                           const cuComplex*         bsrSortedVal,
                                           const int*               bsrSortedRowPtr,
                                           const int*               bsrSortedColInd,
                                           int                      blockDim,
                                           bsric02Info_t            info,
                                           cusparseSolvePolicy_t    policy,
                                           void*                    pInputBuffer) {
#if MUSA_VERSION >= 308
  return musasparseCbsric02_analysis(handle, dirA, mb, nnzb, descrA, reinterpret_cast<const musaComplex*>(bsrSortedVal), bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pInputBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseZbsric02_analysis(cusparseHandle_t         handle,
                                           cusparseDirection_t      dirA,
                                           int                      mb,
                                           int                      nnzb,
                                           const cusparseMatDescr_t descrA,
                                           const cuDoubleComplex*   bsrSortedVal,
                                           const int*               bsrSortedRowPtr,
                                           const int*               bsrSortedColInd,
                                           int                      blockDim,
                                           bsric02Info_t            info,
                                           cusparseSolvePolicy_t    policy,
                                           void*                    pInputBuffer) {
#if MUSA_VERSION >= 308
  return musasparseZbsric02_analysis(handle, dirA, mb, nnzb, descrA, reinterpret_cast<const musaDoubleComplex*>(bsrSortedVal), bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pInputBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSbsric02(cusparseHandle_t         handle,
                                  cusparseDirection_t      dirA,
                                  int                      mb,
                                  int                      nnzb,
                                  const cusparseMatDescr_t descrA,
                                  float*                   bsrSortedVal,
                                  const int*               bsrSortedRowPtr,
                                  const int*               bsrSortedColInd,
                                  int                      blockDim,
                                  bsric02Info_t            info,
                                  cusparseSolvePolicy_t    policy,
                                  void*                    pBuffer) {
#if MUSA_VERSION >= 308
  return musasparseSbsric02(handle, dirA, mb, nnzb, descrA, bsrSortedVal, bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDbsric02(cusparseHandle_t         handle,
                                  cusparseDirection_t      dirA,
                                  int                      mb,
                                  int                      nnzb,
                                  const cusparseMatDescr_t descrA,
                                  double*                  bsrSortedVal,
                                  const int*               bsrSortedRowPtr,
                                  const int*               bsrSortedColInd,
                                  int                      blockDim,
                                  bsric02Info_t            info,
                                  cusparseSolvePolicy_t    policy,
                                  void*                    pBuffer) {
#if MUSA_VERSION >= 308
  return musasparseDbsric02(handle, dirA, mb, nnzb, descrA, bsrSortedVal, bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCbsric02(cusparseHandle_t         handle,
                                  cusparseDirection_t      dirA,
                                  int                      mb,
                                  int                      nnzb,
                                  const cusparseMatDescr_t descrA,
                                  cuComplex*               bsrSortedVal,
                                  const int*               bsrSortedRowPtr,
                                  const int*
                                       bsrSortedColInd,
                                  int                      blockDim,
                                  bsric02Info_t            info,
                                  cusparseSolvePolicy_t    policy,
                                  void*                    pBuffer) {
#if MUSA_VERSION >= 308
  return musasparseCbsric02(handle, dirA, mb, nnzb, descrA, reinterpret_cast<musaComplex*>(bsrSortedVal), bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseZbsric02(cusparseHandle_t         handle,
                                  cusparseDirection_t      dirA,
                                  int                      mb,
                                  int                      nnzb,
                                  const cusparseMatDescr_t descrA,
                                  cuDoubleComplex*         bsrSortedVal,
                                  const int*               bsrSortedRowPtr,
                                  const int*               bsrSortedColInd,
                                  int                      blockDim,
                                  bsric02Info_t            info,
                                  cusparseSolvePolicy_t    policy,
                                  void*                    pBuffer) {
#if MUSA_VERSION >= 308
  return musasparseZbsric02(handle, dirA, mb, nnzb, descrA, reinterpret_cast<musaDoubleComplex*>(bsrSortedVal), bsrSortedRowPtr, bsrSortedColInd, blockDim, info, policy, pBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSgtsv2_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseDgtsv2_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCgtsv2_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseZgtsv2_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSgtsv2(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseDgtsv2(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCgtsv2(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseZgtsv2(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSgtsv2_nopivot_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseDgtsv2_nopivot_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCgtsv2_nopivot_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseZgtsv2_nopivot_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSgtsv2_nopivot(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseDgtsv2_nopivot(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCgtsv2_nopivot(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseZgtsv2_nopivot(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSgtsv2StridedBatch_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseDgtsv2StridedBatch_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCgtsv2StridedBatch_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseZgtsv2StridedBatch_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSgtsv2StridedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseDgtsv2StridedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCgtsv2StridedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseZgtsv2StridedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSgtsvInterleavedBatch_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseDgtsvInterleavedBatch_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCgtsvInterleavedBatch_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseZgtsvInterleavedBatch_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSgtsvInterleavedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseDgtsvInterleavedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCgtsvInterleavedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseZgtsvInterleavedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSgpsvInterleavedBatch_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseDgpsvInterleavedBatch_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCgpsvInterleavedBatch_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseZgpsvInterleavedBatch_bufferSizeExt(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSgpsvInterleavedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseDgpsvInterleavedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCgpsvInterleavedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseZgpsvInterleavedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

#define CUSPARSE_VERSION (musasparseVersionMajor*100000+musasparseVersionMinor*100+musasparseVersionPatch)

// cuSPARSE generic API
#if MUSA_VERSION >= 402
typedef musasparseSpVecDescr_t cusparseSpVecDescr_t;
#else
typedef void* cusparseSpVecDescr_t;
#endif

#if MUSA_VERSION >= 402
typedef musasparseDnVecDescr_t cusparseDnVecDescr_t;
#else
typedef void* cusparseDnVecDescr_t;
#endif

#if MUSA_VERSION >= 402
typedef musasparseSpMatDescr_t cusparseSpMatDescr_t;
#else
typedef void* cusparseSpMatDescr_t;
#endif

#if MUSA_VERSION >= 402
typedef musasparseDnMatDescr_t cusparseDnMatDescr_t;
#else
typedef void* cusparseDnMatDescr_t;
#endif


#if MUSA_VERSION >= 402
typedef musasparseIndexType_t cusparseIndexType_t;
#else
typedef enum {} cusparseIndexType_t;
#endif

#if MUSA_VERSION >= 402
typedef musasparseFormat_t cusparseFormat_t;
#else
typedef enum {} cusparseFormat_t;
#endif


#if MUSA_VERSION >= 402
typedef enum {} cusparseOrder_t;
static musasparseOrder_t convert_hipsparseOrder_t(cusparseOrder_t type) {
    switch(static_cast<int>(type)) {
        case 1 /* CUSPARSE_ORDER_COL */: return MUSASPARSE_ORDER_COLUMN;
        case 2 /* CUSPARSE_ORDER_ROW */: return MUSASPARSE_ORDER_ROW;
        default: throw std::runtime_error("unrecognized type");
    }
}

#else
typedef enum {} cusparseOrder_t;
#endif

#if MUSA_VERSION >= 402
typedef musasparseSpMVAlg_t cusparseSpMVAlg_t;
#else
typedef enum {} cusparseSpMVAlg_t;
#endif

#if MUSA_VERSION >= 50000000
typedef musasparseSpMatAttribute_t cusparseSpMatAttribute_t;
typedef musasparseSpSMAlg_t cusparseSpSMAlg_t;
typedef musasparseSpSMDescr_t cusparseSpSMDescr_t;
#else
typedef enum {} cusparseSpMatAttribute_t;
typedef enum {} cusparseSpSMAlg_t;
typedef void * cusparseSpSMDescr_t;
#endif

#if MUSA_VERSION >= 402
typedef musasparseSpMMAlg_t cusparseSpMMAlg_t;
#else
typedef enum {} cusparseSpMMAlg_t;
#endif

#if MUSA_VERSION >= 402
typedef musasparseSparseToDenseAlg_t cusparseSparseToDenseAlg_t;
#else
typedef enum {} cusparseSparseToDenseAlg_t;
#endif

#if MUSA_VERSION >= 402
typedef musasparseDenseToSparseAlg_t cusparseDenseToSparseAlg_t;
#else
typedef enum {} cusparseDenseToSparseAlg_t;
#endif


cusparseStatus_t cusparseCreateSpVec(cusparseSpVecDescr_t* spVecDescr,
                                     int64_t               size,
                                     int64_t               nnz,
                                     void*                 indices,
                                     void*                 values,
                                     cusparseIndexType_t   idxType,
                                     cusparseIndexBase_t   idxBase,
                                     cudaDataType          valueType) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(valueType);
  return musasparseCreateSpVec(spVecDescr, size, nnz, indices, values, idxType, idxBase, blah);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDestroySpVec(cusparseSpVecDescr_t spVecDescr) {
#if MUSA_VERSION >= 402
  return musasparseDestroySpVec(spVecDescr);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpVecGet(cusparseSpVecDescr_t spVecDescr,
                                  int64_t*             size,
                                  int64_t*             nnz,
                                  void**               indices,
                                  void**               values,
                                  cusparseIndexType_t* idxType,
                                  cusparseIndexBase_t* idxBase,
                                  cudaDataType*        valueType) {
#if MUSA_VERSION >= 402
  return musasparseSpVecGet(spVecDescr, size, nnz, indices, values, idxType, idxBase, reinterpret_cast<musaDataType*>(valueType));
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpVecGetIndexBase(cusparseSpVecDescr_t spVecDescr,
                                           cusparseIndexBase_t* idxBase) {
#if MUSA_VERSION >= 402
  return musasparseSpVecGetIndexBase(spVecDescr, idxBase);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpVecGetValues(cusparseSpVecDescr_t spVecDescr,
                                        void**               values) {
#if MUSA_VERSION >= 402
  return musasparseSpVecGetValues(spVecDescr, values);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpVecSetValues(cusparseSpVecDescr_t spVecDescr,
                                        void*                values) {
#if MUSA_VERSION >= 402
  return musasparseSpVecSetValues(spVecDescr, values);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCreateCoo(cusparseSpMatDescr_t* spMatDescr,
                                   int64_t               rows,
                                   int64_t               cols,
                                   int64_t               nnz,
                                   void*                 cooRowInd,
                                   void*                 cooColInd,
                                   void*                 cooValues,
                                   cusparseIndexType_t   cooIdxType,
                                   cusparseIndexBase_t   idxBase,
                                   cudaDataType          valueType) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(valueType);
  return musasparseCreateCoo(spMatDescr, rows, cols, nnz, cooRowInd, cooColInd, cooValues, cooIdxType, idxBase, blah);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCreateCooAoS(cusparseSpMatDescr_t* spMatDescr,
                                      int64_t               rows,
                                      int64_t               cols,
                                      int64_t               nnz,
                                      void*                 cooInd,
                                      void*                 cooValues,
                                      cusparseIndexType_t   cooIdxType,
                                      cusparseIndexBase_t   idxBase,
                                      cudaDataType          valueType) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(valueType);
  return musasparseCreateCooAoS(spMatDescr, rows, cols, nnz, cooInd, cooValues, cooIdxType, idxBase, blah);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCreateCsr(cusparseSpMatDescr_t* spMatDescr,
                                   int64_t               rows,
                                   int64_t               cols,
                                   int64_t               nnz,
                                   void*                 csrRowOffsets,
                                   void*                 csrColInd,
                                   void*                 csrValues,
                                   cusparseIndexType_t   csrRowOffsetsType,
                                   cusparseIndexType_t   csrColIndType,
                                   cusparseIndexBase_t   idxBase,
                                   cudaDataType          valueType) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(valueType);
  return musasparseCreateCsr(spMatDescr, rows, cols, nnz, csrRowOffsets, csrColInd, csrValues, csrRowOffsetsType, csrColIndType, idxBase, blah);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCreateCsc(cusparseSpMatDescr_t* spMatDescr,
                                   int64_t               rows,
                                   int64_t               cols,
                                   int64_t               nnz,
                                   void*                 cscColOffsets,
                                   void*                 cscRowInd,
                                   void*                 cscValues,
                                   cusparseIndexType_t   cscColOffsetsType,
                                   cusparseIndexType_t   cscRowIndType,
                                   cusparseIndexBase_t   idxBase,
                                   cudaDataType          valueType) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(valueType);
  return musasparseCreateCsc(spMatDescr, rows, cols, nnz, cscColOffsets, cscRowInd, cscValues, cscColOffsetsType, cscRowIndType, idxBase, blah);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDestroySpMat(cusparseSpMatDescr_t spMatDescr) {
#if MUSA_VERSION >= 402
  return musasparseDestroySpMat(spMatDescr);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCooGet(cusparseSpMatDescr_t spMatDescr,
                                int64_t*             rows,
                                int64_t*             cols,
                                int64_t*             nnz,
                                void**               cooRowInd,  // COO row indices
                                void**               cooColInd,  // COO column indices
                                void**               cooValues,  // COO values
                                cusparseIndexType_t* idxType,
                                cusparseIndexBase_t* idxBase,
                                cudaDataType*        valueType) {
#if MUSA_VERSION >= 402
  return musasparseCooGet(spMatDescr, rows, cols, nnz, cooRowInd, cooColInd, cooValues, idxType, idxBase, reinterpret_cast<musaDataType*>(valueType));
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCooAoSGet(cusparseSpMatDescr_t spMatDescr,
                                   int64_t*             rows,
                                   int64_t*             cols,
                                   int64_t*             nnz,
                                   void**               cooInd,     // COO indices
                                   void**               cooValues,  // COO values
                                   cusparseIndexType_t* idxType,
                                   cusparseIndexBase_t* idxBase,
                                   cudaDataType*        valueType) {
#if MUSA_VERSION >= 402
  return musasparseCooAoSGet(spMatDescr, rows, cols, nnz, cooInd, cooValues, idxType, idxBase, reinterpret_cast<musaDataType*>(valueType));
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCsrGet(cusparseSpMatDescr_t spMatDescr,
                                int64_t*             rows,
                                int64_t*             cols,
                                int64_t*             nnz,
                                void**               csrRowOffsets,
                                void**               csrColInd,
                                void**               csrValues,
                                cusparseIndexType_t* csrRowOffsetsType,
                                cusparseIndexType_t* csrColIndType,
                                cusparseIndexBase_t* idxBase,
                                cudaDataType*        valueType) {
#if MUSA_VERSION >= 402
  return musasparseCsrGet(spMatDescr, rows, cols, nnz, csrRowOffsets, csrColInd, csrValues, csrRowOffsetsType, csrColIndType, idxBase, reinterpret_cast<musaDataType*>(valueType));
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCsrSetPointers(cusparseSpMatDescr_t spMatDescr,
                                        void*                csrRowOffsets,
                                        void*                csrColInd,
                                        void*                csrValues) {
#if MUSA_VERSION >= 402
  return musasparseCsrSetPointers(spMatDescr, csrRowOffsets, csrColInd, csrValues);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpMatGetSize(cusparseSpMatDescr_t spMatDescr,
                                      int64_t*             rows,
                                      int64_t*             cols,
                                      int64_t*             nnz) {
#if MUSA_VERSION >= 402
  return musasparseSpMatGetSize(spMatDescr, rows, cols, nnz);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpMatGetFormat(cusparseSpMatDescr_t spMatDescr,
                                        cusparseFormat_t*    format) {
#if MUSA_VERSION >= 402
  return musasparseSpMatGetFormat(spMatDescr, format);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpMatGetIndexBase(cusparseSpMatDescr_t spMatDescr,
                                           cusparseIndexBase_t* idxBase) {
#if MUSA_VERSION >= 402
  return musasparseSpMatGetIndexBase(spMatDescr, idxBase);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpMatGetValues(cusparseSpMatDescr_t spMatDescr,
                                        void**               values) {
#if MUSA_VERSION >= 402
  return musasparseSpMatGetValues(spMatDescr, values);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpMatSetValues(cusparseSpMatDescr_t spMatDescr,
                                        void*                values) {
#if MUSA_VERSION >= 402
  return musasparseSpMatSetValues(spMatDescr, values);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpMatGetStridedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSpMatSetStridedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSpMatSetAttribute(cusparseSpMatDescr_t     spMatDescr,
                                           cusparseSpMatAttribute_t attribute,
                                           void*                    data,
                                           size_t                   dataSize) {
#if MUSA_VERSION >= 50000000
  return musasparseSpMatSetAttribute(spMatDescr, attribute, data, dataSize);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCreateDnVec(cusparseDnVecDescr_t* dnVecDescr,
                                     int64_t               size,
                                     void*                 values,
                                     cudaDataType          valueType) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(valueType);
  return musasparseCreateDnVec(dnVecDescr, size, values, blah);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDestroyDnVec(cusparseDnVecDescr_t dnVecDescr) {
#if MUSA_VERSION >= 402
  return musasparseDestroyDnVec(dnVecDescr);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDnVecGet(cusparseDnVecDescr_t dnVecDescr,
                                  int64_t*             size,
                                  void**               values,
                                  cudaDataType*        valueType) {
#if MUSA_VERSION >= 402
  return musasparseDnVecGet(dnVecDescr, size, values, reinterpret_cast<musaDataType*>(valueType));
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDnVecGetValues(cusparseDnVecDescr_t dnVecDescr,
                                        void**               values) {
#if MUSA_VERSION >= 402
  return musasparseDnVecGetValues(dnVecDescr, values);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDnVecSetValues(cusparseDnVecDescr_t dnVecDescr,
                                        void*                values) {
#if MUSA_VERSION >= 402
  return musasparseDnVecSetValues(dnVecDescr, values);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseCreateDnMat(cusparseDnMatDescr_t* dnMatDescr,
                                     int64_t               rows,
                                     int64_t               cols,
                                     int64_t               ld,
                                     void*                 values,
                                     cudaDataType          valueType,
                                     cusparseOrder_t       order) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(valueType);
  musasparseOrder_t blah2 = convert_hipsparseOrder_t(order);
  return musasparseCreateDnMat(dnMatDescr, rows, cols, ld, values, blah, blah2);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDestroyDnMat(cusparseDnMatDescr_t dnMatDescr) {
#if MUSA_VERSION >= 402
  return musasparseDestroyDnMat(dnMatDescr);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDnMatGet(cusparseDnMatDescr_t dnMatDescr,
                                  int64_t*             rows,
                                  int64_t*             cols,
                                  int64_t*             ld,
                                  void**               values,
                                  cudaDataType*        type,
                                  cusparseOrder_t*     order) {
#if MUSA_VERSION >= 402
  musasparseOrder_t blah2 = convert_hipsparseOrder_t(*order);
  return musasparseDnMatGet(dnMatDescr, rows, cols, ld, values, reinterpret_cast<musaDataType*>(type), &blah2);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDnMatGetValues(cusparseDnMatDescr_t dnMatDescr,
                                        void**               values) {
#if MUSA_VERSION >= 402
  return musasparseDnMatGetValues(dnMatDescr, values);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDnMatSetValues(cusparseDnMatDescr_t dnMatDescr,
                                        void*                values) {
#if MUSA_VERSION >= 402
  return musasparseDnMatSetValues(dnMatDescr, values);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDnMatGetStridedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseDnMatSetStridedBatch(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSpVV_bufferSize(cusparseHandle_t     handle,
                                         cusparseOperation_t  opX,
                                         cusparseSpVecDescr_t vecX,
                                         cusparseDnVecDescr_t vecY,
                                         const void*          result,
                                         cudaDataType         computeType,
                                         size_t*              bufferSize) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(computeType);
  return musasparseSpVV_bufferSize(handle, opX, vecX, vecY, const_cast<void*>(result), blah, bufferSize);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpVV(cusparseHandle_t     handle,
                              cusparseOperation_t  opX,
                              cusparseSpVecDescr_t vecX,
                              cusparseDnVecDescr_t vecY,
                              void*                result,
                              cudaDataType         computeType,
                              void*                externalBuffer) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(computeType);
  return musasparseSpVV(handle, opX, vecX, vecY, result, blah, externalBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpMV_bufferSize(cusparseHandle_t    handle,
                                         cusparseOperation_t opA,
                                         const void*         alpha,
                                         cusparseSpMatDescr_t matA,
                                         cusparseDnVecDescr_t vecX,
                                         const void*          beta,
                                         cusparseDnVecDescr_t vecY,
                                         cudaDataType         computeType,
                                         cusparseSpMVAlg_t    alg,
                                         size_t*              bufferSize) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(computeType);
  return musasparseSpMV_bufferSize(handle, opA, alpha, matA, vecX, beta, vecY, blah, alg, bufferSize);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpMV(cusparseHandle_t     handle,
                              cusparseOperation_t  opA,
                              const void*          alpha,
                              cusparseSpMatDescr_t matA,
                              cusparseDnVecDescr_t vecX,
                              const void*          beta,
                              cusparseDnVecDescr_t vecY,
                              cudaDataType         computeType,
                              cusparseSpMVAlg_t    alg,
                              void*                externalBuffer) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(computeType);
  return musasparseSpMV(handle, opA, alpha, matA, vecX, beta, vecY, blah, alg, externalBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpSM_createDescr(cusparseSpSMDescr_t* descr) {
#if MUSA_VERSION >= 50000000
  return musasparseSpSM_createDescr(descr);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpSM_destroyDescr(cusparseSpSMDescr_t descr) {
#if MUSA_VERSION >= 50000000
  return musasparseSpSM_destroyDescr(descr);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpSM_bufferSize(cusparseHandle_t     handle,
                                         cusparseOperation_t  opA,
                                         cusparseOperation_t  opB,
                                         const void*          alpha,
                                         cusparseSpMatDescr_t matA,
                                         cusparseDnMatDescr_t matB,
                                         cusparseDnMatDescr_t matC,
                                         cudaDataType         computeType,
                                         cusparseSpSMAlg_t    alg,
                                         cusparseSpSMDescr_t  spsmDescr,
                                         size_t*              bufferSize) {
#if MUSA_VERSION >= 50000000
  musaDataType computeType1 = convert_hipDatatype(computeType);
  return musasparseSpSM_bufferSize(handle, opA, opB, alpha, matA, matB, matC, computeType1, alg, spsmDescr, bufferSize);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpSM_analysis(cusparseHandle_t     handle,
                                       cusparseOperation_t  opA,
                                       cusparseOperation_t  opB,
                                       const void*          alpha,
                                       cusparseSpMatDescr_t matA,
                                       cusparseDnMatDescr_t matB,
                                       cusparseDnMatDescr_t matC,
                                       cudaDataType         computeType,
                                       cusparseSpSMAlg_t    alg,
                                       cusparseSpSMDescr_t  spsmDescr,
                                       void*                externalBuffer) {
#if MUSA_VERSION >= 50000000
  musaDataType computeType1 = convert_hipDatatype(computeType);
  return musasparseSpSM_analysis(handle, opA, opB, alpha, matA, matB, matC, computeType1, alg, spsmDescr, externalBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

// See cusparse.pyx for a comment
cusparseStatus_t cusparseSpSM_solve(cusparseHandle_t     handle,
                                    cusparseOperation_t  opA,
                                    cusparseOperation_t  opB,
                                    const void*          alpha,
                                    cusparseSpMatDescr_t matA,
                                    cusparseDnMatDescr_t matB,
                                    cusparseDnMatDescr_t matC,
                                    cudaDataType         computeType,
                                    cusparseSpSMAlg_t    alg,
                                    cusparseSpSMDescr_t  spsmDescr,
                                    void*                externalBuffer) {
#if MUSA_VERSION >= 50000000
  musaDataType computeType1 = convert_hipDatatype(computeType);
  return musasparseSpSM_solve(handle, opA, opB, alpha, matA, matB, matC, computeType1, alg, spsmDescr, externalBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpMM_bufferSize(cusparseHandle_t     handle,
                                         cusparseOperation_t  opA,
                                         cusparseOperation_t  opB,
                                         const void*          alpha,
                                         cusparseSpMatDescr_t matA,
                                         cusparseDnMatDescr_t matB,
                                         const void*          beta,
                                         cusparseDnMatDescr_t matC,
                                         cudaDataType         computeType,
                                         cusparseSpMMAlg_t    alg,
                                         size_t*              bufferSize) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(computeType);
  return musasparseSpMM_bufferSize(handle, opA, opB, alpha, matA, matB, beta, matC, blah, alg, bufferSize);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSpMM(cusparseHandle_t     handle,
                              cusparseOperation_t  opA,
                              cusparseOperation_t  opB,
                              const void*          alpha,
                              cusparseSpMatDescr_t matA,
                              cusparseDnMatDescr_t matB,
                              const void*          beta,
                              cusparseDnMatDescr_t matC,
                              cudaDataType         computeType,
                              cusparseSpMMAlg_t    alg,
                              void*                externalBuffer) {
#if MUSA_VERSION >= 402
  musaDataType blah = convert_hipDatatype(computeType);
  return musasparseSpMM(handle, opA, opB, alpha, matA, matB, beta, matC, blah, alg, externalBuffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseConstrainedGeMM_bufferSize(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseConstrainedGeMM(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSparseToDense_bufferSize(cusparseHandle_t           handle,
                                                  cusparseSpMatDescr_t       matA,
                                                  cusparseDnMatDescr_t       matB,
                                                  cusparseSparseToDenseAlg_t alg,
                                                  size_t*                    bufferSize) {
#if MUSA_VERSION >= 402
  return musasparseSparseToDense_bufferSize(handle, matA, matB, alg, bufferSize);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseSparseToDense(cusparseHandle_t           handle,
                                       cusparseSpMatDescr_t       matA,
                                       cusparseDnMatDescr_t       matB,
                                       cusparseSparseToDenseAlg_t alg,
                                       void*                      buffer) {
#if MUSA_VERSION >= 402
  return musasparseSparseToDense(handle, matA, matB, alg, buffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDenseToSparse_bufferSize(cusparseHandle_t           handle,
                                                  cusparseDnMatDescr_t       matA,
                                                  cusparseSpMatDescr_t       matB,
                                                  cusparseDenseToSparseAlg_t alg,
                                                  size_t*                    bufferSize) {
#if MUSA_VERSION >= 402
  return musasparseDenseToSparse_bufferSize(handle, matA, matB, alg, bufferSize);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDenseToSparse_analysis(cusparseHandle_t           handle,
                                                cusparseDnMatDescr_t       matA,
                                                cusparseSpMatDescr_t       matB,
                                                cusparseDenseToSparseAlg_t alg,
                                                void*                      buffer) {
#if MUSA_VERSION >= 402
  return musasparseDenseToSparse_analysis(handle, matA, matB, alg, buffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

cusparseStatus_t cusparseDenseToSparse_convert(cusparseHandle_t           handle,
                                               cusparseDnMatDescr_t       matA,
                                               cusparseSpMatDescr_t       matB,
                                               cusparseDenseToSparseAlg_t alg,
                                               void*                      buffer) {
#if MUSA_VERSION >= 402
  return musasparseDenseToSparse_convert(handle, matA, matB, alg, buffer);
#else
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
#endif
}

typedef enum {} cusparseCsr2CscAlg_t;

cusparseStatus_t cusparseCsr2cscEx2_bufferSize(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseCsr2cscEx2(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

typedef void* cusparseSpGEMMDescr_t;
typedef enum {} cusparseSpGEMMAlg_t;

cusparseStatus_t cusparseSpGEMM_createDescr(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSpGEMM_destroyDescr(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSpGEMM_workEstimation(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSpGEMM_compute(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseSpGEMM_copy(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

cusparseStatus_t cusparseGather(...) {
  return MUSASPARSE_STATUS_NOT_SUPPORTED;
}

///////////////////////////////////////////////////////////////////////////////
// Definitions are for compatibility
///////////////////////////////////////////////////////////////////////////////

cusparseStatus_t cusparseSnnz_compress(cusparseHandle_t         handle,
                                       int                      m,
                                       const cusparseMatDescr_t descr,
                                       const float*             csrSortedValA,
                                       const int*               csrSortedRowPtrA,
                                       int*                     nnzPerRow,
                                       int*                     nnzC,
                                       float                    tol) {
  return musasparseSnnz_compress(handle, m, descr, csrSortedValA, csrSortedRowPtrA, nnzPerRow, nnzC, tol);
}

cusparseStatus_t cusparseDnnz_compress(cusparseHandle_t         handle,
                                       int                      m,
                                       const cusparseMatDescr_t descr,
                                       const double*            csrSortedValA,
                                       const int*               csrSortedRowPtrA,
                                       int*                     nnzPerRow,
                                       int*                     nnzC,
                                       double                   tol) {
  return musasparseDnnz_compress(handle, m, descr, csrSortedValA, csrSortedRowPtrA, nnzPerRow, nnzC, tol);
}

cusparseStatus_t cusparseCnnz_compress(cusparseHandle_t         handle,
                                       int                      m,
                                       const cusparseMatDescr_t descr,
                                       const cuComplex*         csrSortedValA,
                                       const int*               csrSortedRowPtrA,
                                       int*                     nnzPerRow,
                                       int*                     nnzC,
                                       cuComplex                tol) {
  musaComplex blah;
  blah.x=tol.x;
  blah.y=tol.y;
  return musasparseCnnz_compress(handle, m, descr, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedRowPtrA, nnzPerRow, nnzC, blah);
}

cusparseStatus_t cusparseZnnz_compress(cusparseHandle_t         handle,
                                       int                      m,
                                       const cusparseMatDescr_t descr,
                                       const cuDoubleComplex*   csrSortedValA,
                                       const int*               csrSortedRowPtrA,
                                       int*                     nnzPerRow,
                                       int*                     nnzC,
                                       cuDoubleComplex          tol) {
  musaDoubleComplex blah;
  blah.x=tol.x;
  blah.y=tol.y;
  return musasparseZnnz_compress(handle, m, descr, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedRowPtrA, nnzPerRow, nnzC, blah);
}

cusparseStatus_t cusparseScsr2csr_compress(cusparseHandle_t         handle,
                                           int                      m,
                                           int                      n,
                                           const cusparseMatDescr_t descrA,
                                           const float*             csrSortedValA,
                                           const int*               csrSortedColIndA,
                                           const int*               csrSortedRowPtrA,
                                           int                      nnzA,
                                           const int*               nnzPerRow,
                                           float*                   csrSortedValC,
                                           int*                     csrSortedColIndC,
                                           int*                     csrSortedRowPtrC,
                                           float                    tol) {
  return musasparseScsr2csr_compress(handle, m, n, descrA, csrSortedValA, csrSortedColIndA, csrSortedRowPtrA, nnzA, nnzPerRow, csrSortedValC, csrSortedColIndC, csrSortedRowPtrC, tol);
}

cusparseStatus_t cusparseDcsr2csr_compress(cusparseHandle_t         handle,
                                           int                      m,
                                           int                      n,
                                           const cusparseMatDescr_t descrA,
                                           const double*            csrSortedValA,
                                           const int*               csrSortedColIndA,
                                           const int*               csrSortedRowPtrA,
                                           int                      nnzA,
                                           const int*               nnzPerRow,
                                           double*                  csrSortedValC,
                                           int*                     csrSortedColIndC,
                                           int*                     csrSortedRowPtrC,
                                           double                   tol) {
  return musasparseDcsr2csr_compress(handle, m, n, descrA, csrSortedValA, csrSortedColIndA, csrSortedRowPtrA, nnzA, nnzPerRow, csrSortedValC, csrSortedColIndC, csrSortedRowPtrC, tol);
}

cusparseStatus_t cusparseCcsr2csr_compress(cusparseHandle_t         handle,
                                           int                      m,
                                           int                      n,
                                           const cusparseMatDescr_t descrA,
                                           const cuComplex*         csrSortedValA,
                                           const int*               csrSortedColIndA,
                                           const int*               csrSortedRowPtrA,
                                           int                      nnzA,
                                           const int*               nnzPerRow,
                                           cuComplex*               csrSortedValC,
                                           int*                     csrSortedColIndC,
                                           int*                     csrSortedRowPtrC,
                                           cuComplex                tol) {
  musaComplex blah;
  blah.x=tol.x;
  blah.y=tol.y;
  return musasparseCcsr2csr_compress(handle, m, n, descrA, reinterpret_cast<const musaComplex*>(csrSortedValA), csrSortedColIndA, csrSortedRowPtrA, nnzA, nnzPerRow, reinterpret_cast<musaComplex*>(csrSortedValC), csrSortedColIndC, csrSortedRowPtrC, blah);
}

cusparseStatus_t cusparseZcsr2csr_compress(cusparseHandle_t         handle,
                                           int                      m,
                                           int                      n,
                                           const cusparseMatDescr_t descrA,
                                           const cuDoubleComplex*   csrSortedValA,
                                           const int*               csrSortedColIndA,
                                           const int*               csrSortedRowPtrA,
                                           int                      nnzA,
                                           const int*               nnzPerRow,
                                           cuDoubleComplex*         csrSortedValC,
                                           int*                     csrSortedColIndC,
                                           int*                     csrSortedRowPtrC,
                                           cuDoubleComplex          tol) {
  musaDoubleComplex blah;
  blah.x=tol.x;
  blah.y=tol.y;
  return musasparseZcsr2csr_compress(handle, m, n, descrA, reinterpret_cast<const musaDoubleComplex*>(csrSortedValA), csrSortedColIndA, csrSortedRowPtrA, nnzA, nnzPerRow, reinterpret_cast<musaDoubleComplex*>(csrSortedValC), csrSortedColIndC, csrSortedRowPtrC, blah);
}

}  // extern "C"


#endif  // INCLUDE_GUARD_MUSA_CUPY_MUSASPARSE_H
