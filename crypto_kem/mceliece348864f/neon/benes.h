/*
 * Zero-transpose 32-Q-register ARM64 NEON Benes network (n = 4096) for mceliece348864{,f}.
 */
#ifndef BENES_H
#define BENES_H

#include "params.h"
#include "vec128.h"
#include <stdint.h>

#define benes CRYPTO_NAMESPACE(benes)

void benes(vec128 *r, const unsigned char *bits, int rev);

#endif
