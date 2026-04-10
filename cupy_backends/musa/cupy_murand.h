#ifndef INCLUDE_GUARD_MUSA_CUPY_MUSARAND_H
#define INCLUDE_GUARD_MUSA_CUPY_MUSARAND_H

#include <murand/murand.h>
#include "cupy_musa_common.h"

extern "C" {

typedef enum {} curandOrdering_t;
typedef musarandRngType curandRngType_t;
typedef musarandStatus_t curandStatus_t;

typedef musarandGenerator_t curandGenerator_t;

curandRngType_t convert_murandRngType(curandRngType_t t) {
    switch(static_cast<int>(t)) {
    case 100: return MUSARAND_RNG_PSEUDO_DEFAULT;
    case 101: return MUSARAND_RNG_PSEUDO_XORWOW;
    case 121: return MUSARAND_RNG_PSEUDO_MRG32K3A;
    case 141: return MUSARAND_RNG_PSEUDO_MTGP32;
    case 142: return MUSARAND_RNG_PSEUDO_MT19937;
    case 161: return MUSARAND_RNG_PSEUDO_PHILOX4_32_10;
    case 200: return MUSARAND_RNG_QUASI_DEFAULT;
    case 201: return MUSARAND_RNG_QUASI_SOBOL32;
    case 202: return MUSARAND_RNG_QUASI_SCRAMBLED_SOBOL32;
    case 203: return MUSARAND_RNG_QUASI_SOBOL64;
    case 204: return MUSARAND_RNG_QUASI_SCRAMBLED_SOBOL64;
    }
    return MUSARAND_RNG_TEST;
}

// curandGenerator_t
curandStatus_t curandCreateGenerator(curandGenerator_t *generator, curandRngType_t rng_type) {
    rng_type = convert_murandRngType(rng_type);
    return musarandCreateGenerator(generator, rng_type);
}

curandStatus_t curandDestroyGenerator(curandGenerator_t generator) {
    return musarandDestroyGenerator(generator);
}

curandStatus_t curandGetVersion(int *version) {
    return musarandGetVersion(version);
}


// Stream
curandStatus_t curandSetStream(curandGenerator_t generator, cudaStream_t stream) {
    return musarandSetStream(generator, stream);
}

curandStatus_t curandSetPseudoRandomGeneratorSeed(curandGenerator_t generator, unsigned long long seed) {
    return musarandSetPseudoRandomGeneratorSeed(generator, seed);
}

curandStatus_t curandSetGeneratorOffset(curandGenerator_t generator, unsigned long long offset) {
    return musarandSetGeneratorOffset(generator, offset);
}

curandStatus_t curandSetGeneratorOrdering(...) {
    return MUSARAND_STATUS_NOT_IMPLEMENTED;
}


// Generation functions
curandStatus_t curandGenerate(curandGenerator_t generator, unsigned int *output_data, size_t n) {
    return musarandGenerate(generator, output_data, n);
}

curandStatus_t curandGenerateLongLong(...) {
    return MUSARAND_STATUS_NOT_IMPLEMENTED;
}

curandStatus_t curandGenerateUniform(curandGenerator_t generator, float *output_data, size_t n) {
    return musarandGenerateUniform(generator, output_data, n);
}

curandStatus_t curandGenerateUniformDouble(curandGenerator_t generator, double *output_data, size_t n) {
    return musarandGenerateUniformDouble(generator, output_data, n);
}

curandStatus_t curandGenerateNormal(curandGenerator_t generator, float *output_data, size_t n, float mean, float stddev) {
    return musarandGenerateNormal(generator, output_data, n, mean, stddev);
}

curandStatus_t curandGenerateNormalDouble(curandGenerator_t generator, double *output_data, size_t n, double mean, double stddev) {
    return musarandGenerateNormalDouble(generator, output_data, n, mean, stddev);
}

curandStatus_t curandGenerateLogNormal(curandGenerator_t generator, float *output_data, size_t n, float mean, float stddev) {
    return musarandGenerateLogNormal(generator, output_data, n, mean, stddev);
}

curandStatus_t curandGenerateLogNormalDouble(curandGenerator_t generator, double *output_data, size_t n, double mean, double stddev) {
    return musarandGenerateLogNormalDouble(generator, output_data, n, mean, stddev);
}

curandStatus_t curandGeneratePoisson(curandGenerator_t generator, unsigned int *output_data, size_t n, double lambda) {
    return musarandGeneratePoisson(generator, output_data, n, lambda);
}

} // extern "C"

#endif // #ifndef INCLUDE_GUARD_MUSA_CUPY_MUSARAND_H
