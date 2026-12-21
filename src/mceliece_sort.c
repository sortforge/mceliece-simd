/*
 * Constant-time standalone int16/int32/int64 odd-even merge sorter for libmceliece_simd.
 * Zero secret-dependent branches, zero secret-dependent memory accesses, zero signed overflow UB.
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */
#include <stddef.h>
#include <stdint.h>

volatile uint64_t mceliece_simd_internal_optblocker_64 = 0;

static inline void minmax_i16(int16_t *a, int16_t *b) {
    uint32_t ua = (uint32_t)(uint16_t)*a ^ 0x8000u;
    uint32_t ub = (uint32_t)(uint16_t)*b ^ 0x8000u;
    uint32_t borrow = (ub - ua) >> 31;
    uint32_t mask = 0u - (borrow ^ (uint32_t)mceliece_simd_internal_optblocker_64);
    uint16_t x = (uint16_t)(((uint16_t)*a ^ (uint16_t)*b) & (uint16_t)mask);
    *a = (int16_t)((uint16_t)*a ^ x);
    *b = (int16_t)((uint16_t)*b ^ x);
}

static inline void minmax_i32(int32_t *a, int32_t *b) {
    uint64_t ua = (uint64_t)(uint32_t)*a ^ 0x80000000ULL;
    uint64_t ub = (uint64_t)(uint32_t)*b ^ 0x80000000ULL;
    uint64_t borrow = (ub - ua) >> 63;
    uint64_t mask = 0ULL - (borrow ^ mceliece_simd_internal_optblocker_64);
    uint32_t x = ((uint32_t)*a ^ (uint32_t)*b) & (uint32_t)mask;
    *a = (int32_t)((uint32_t)*a ^ x);
    *b = (int32_t)((uint32_t)*b ^ x);
}

static inline void minmax_i64(int64_t *a, int64_t *b) {
    uint64_t ua = (uint64_t)*a ^ (1ULL << 63);
    uint64_t ub = (uint64_t)*b ^ (1ULL << 63);
    uint64_t diff = ub - ua;
    uint64_t borrow = ((ua & ~ub) | (~(ua ^ ub) & diff)) >> 63;
    uint64_t mask = 0ULL - (borrow ^ mceliece_simd_internal_optblocker_64);
    uint64_t x = ((uint64_t)*a ^ (uint64_t)*b) & mask;
    *a = (int64_t)((uint64_t)*a ^ x);
    *b = (int64_t)((uint64_t)*b ^ x);
}

#define DEFINE_CT_SORT(NAME, T, MINMAX)                                        \
void NAME(void *array, long long n) {                                          \
    T *x = (T *)array;                                                         \
    long long top, p, q, r, i;                                                 \
    if (n < 2) return;                                                         \
    top = 1;                                                                   \
    while (top < n - top) top += top;                                          \
    for (p = top; p > 0; p >>= 1) {                                            \
        for (i = 0; i < n - p; ++i) {                                          \
            if (!(i & p)) {                                                    \
                MINMAX(&x[i], &x[i + p]);                                      \
            }                                                                  \
        }                                                                      \
        i = 0;                                                                 \
        for (q = top; q > p; q >>= 1) {                                        \
            for (; i < n - q; ++i) {                                           \
                if (!(i & p)) {                                                \
                    T a = x[i + p];                                            \
                    for (r = q; r > p; r >>= 1) {                              \
                        MINMAX(&a, &x[i + r]);                                 \
                    }                                                          \
                    x[i + p] = a;                                              \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

DEFINE_CT_SORT(mceliece_simd_internal_sort_i16, int16_t, minmax_i16)
DEFINE_CT_SORT(mceliece_simd_internal_sort_i32, int32_t, minmax_i32)
DEFINE_CT_SORT(mceliece_simd_internal_sort_i64, int64_t, minmax_i64)
