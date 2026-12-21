/*
 * Constant-time ARM64 NEON Nassimi-Sahni controlbits generation.
 * Backed by vendored ttsort NEON int32 sorter (isolated inside supercop_kem/).
 */
#ifndef CONTROLBITS_H
#define CONTROLBITS_H

#include "params.h"
#include <inttypes.h>

#define controlbitsfrompermutation CRYPTO_NAMESPACE(controlbitsfrompermutation)
#define cb_sort_int32 CRYPTO_NAMESPACE(cb_sort_int32)

extern void cb_sort_int32(int32_t *x, long long n);
extern void controlbitsfrompermutation(unsigned char *out, const int16_t *pi,
                                       long long w, long long n);

#endif
