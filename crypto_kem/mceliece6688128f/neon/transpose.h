/*
 * ARM64 NEON register-resident bit-matrix transposes (64x64 and dual 64x64).
 */
#ifndef TRANSPOSE_H
#define TRANSPOSE_H

#include "params.h"
#include "vec128.h"
#include <stdint.h>

#define transpose_64x64 CRYPTO_NAMESPACE(transpose_64x64)
#define transpose_64x128_sp CRYPTO_NAMESPACE(transpose_64x128_sp)

void transpose_64x64(uint64_t *in);
void transpose_64x128_sp(vec128 *in);

#endif
