#ifndef MCELIECE_SIMD_SHIM_SORT_INT32_H
#define MCELIECE_SIMD_SHIM_SORT_INT32_H
extern void mceliece_simd_internal_sort_i32(void *array, long long n);
#define crypto_sort_int32 mceliece_simd_internal_sort_i32
#endif
