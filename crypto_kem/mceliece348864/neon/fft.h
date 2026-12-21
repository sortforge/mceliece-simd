#ifndef FFT_H
#define FFT_H

#include "params.h"
#include "vec128.h"
#include <stdint.h>

#define fft CRYPTO_NAMESPACE(fft)

void fft(vec128 out[][GFBITS], uint64_t *in);

#endif
