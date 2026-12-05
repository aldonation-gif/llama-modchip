#pragma once
#include <stdint.h>
#include <stdbool.h>

#if defined(__VXE__) || defined(__VXE2__)
#include <vecintrin.h>
#endif

#ifdef _MSC_VER
#define NOINLINE __declspec(noinline)
#else
#define NOINLINE __attribute__((__noinline__))
#endif

#ifdef __cplusplus
extern "C" {
#endif

bool llamafile_sgemm(const struct ggml_compute_params * params, int64_t, int64_t, int64_t,
                     const void *, int64_t, const void *, int64_t, void *, int64_t,
                     int, int, int);

// modchip: bf16 A x f32 B holding bf16-rounded values (see sgemm.cpp)
bool llamafile_sgemm_bf16_f32b(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                               const void *A, int64_t lda, const void *B, int64_t ldb, void *C, int64_t ldc);

#ifdef __cplusplus
}
#endif
