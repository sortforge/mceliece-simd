#ifndef SK_GEN_H
#define SK_GEN_H

#include "params.h"
#include "gf.h"
#include <stdint.h>

#define genpoly_gen CRYPTO_NAMESPACE(genpoly_gen)

int genpoly_gen(gf *out, gf *f);

#endif
