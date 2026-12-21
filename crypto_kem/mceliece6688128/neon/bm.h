#ifndef BM_H
#define BM_H

#include "params.h"
#include "vec128.h"

#define bm CRYPTO_NAMESPACE(bm)

void bm(vec128 *out, vec128 in[][GFBITS]);

#endif
