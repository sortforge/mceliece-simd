#ifndef FFT_H
#define FFT_H

#include "params.h"
#include "vec128.h"

#define fft CRYPTO_NAMESPACE(fft)

void fft(vec128 out[][GFBITS], vec128 *in);

#endif
