#ifndef PK_GEN_H
#define PK_GEN_H

#include "params.h"
#include "gf.h"
#include <stdint.h>

#define pk_gen CRYPTO_NAMESPACE(pk_gen)

int pk_gen(unsigned char *pk, const unsigned char *irr, uint32_t *perm, int16_t *pi, uint64_t *pivots);

#endif
