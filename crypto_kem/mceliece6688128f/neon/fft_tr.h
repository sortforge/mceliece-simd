#ifndef FFT_TR_H
#define FFT_TR_H

#include "params.h"
#include "vec128.h"

#define fft_tr CRYPTO_NAMESPACE(fft_tr)

void fft_tr(vec128 out[][GFBITS], vec128 in[][GFBITS]);

#endif
