#ifndef BM_H
#define BM_H

#include "params.h"
#include "vec128.h"
#include <stdint.h>

#define bm CRYPTO_NAMESPACE(bm)

void bm(uint64_t out[GFBITS], vec128 in[GFBITS]);

#endif
