#ifndef MCELIECE_SIMD_SHIM_SORT_INT16_H
#define MCELIECE_SIMD_SHIM_SORT_INT16_H
extern void mceliece_simd_internal_sort_i16(void *array, long long n);
#define crypto_sort_int16 mceliece_simd_internal_sort_i16
#endif
