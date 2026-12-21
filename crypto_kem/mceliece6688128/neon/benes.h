/*
 * Zero-transpose 32-Q-register ARM64 NEON Benes network (n = 8192) for mceliece6688128{,f}.
 */
#ifndef BENES_H
#define BENES_H

#include "params.h"
#include "vec128.h"

#define benes CRYPTO_NAMESPACE(benes)

void benes(vec128 *r, const unsigned char *bits, int rev);

#endif
