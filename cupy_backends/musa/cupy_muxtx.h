#ifndef INCLUDE_GUARD_MUSA_CUPY_MUXTX_H
#define INCLUDE_GUARD_MUSA_CUPY_MUXTX_H

/* NVTX-shaped markers for MUSA builds. Replace with vendor muxtx headers when
 * the installed toolkit exposes them and wire through cupy_tx.h. */

#define NVTX_VERSION 1

extern "C" {

void nvtxMarkA(const char* message) {
    (void)message;
}

int nvtxRangePushA(const char* message) {
    (void)message;
    return 0;
}

int nvtxRangePop() {
    return 0;
}

}

#endif  // #ifndef INCLUDE_GUARD_MUSA_CUPY_MUXTX_H
