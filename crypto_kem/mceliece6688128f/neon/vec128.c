/*
 * Zero-spill 30-Q-register ARM64 NEON 6+7 Karatsuba bitsliced GF(2^13)
 * arithmetic modulo x^13 + x^4 + x^3 + x + 1 for mceliece6688128{,f}.
 *
 * Diagonal 6+7 Karatsuba with pre-reduced modulo-(x^13+x^4+x^3+x+1) accumulation:
 * 134 ANDs (down from 169 in Horner), 0 loops, 0 Q-spills at -O3 and -Os.
 */
#include "vec128_gf.h"
#include "crypto_uint64.h"

void vec128_mul(vec128 *h, const vec128 *f, const vec128 *g)
{
    __asm__ volatile(
        "ldp q0, q1, [%[f], #0]\n\t"
        "ldp q7, q8, [%[g], #0]\n\t"
        "ldp q2, q3, [%[f], #32]\n\t"
        "ldp q9, q10, [%[g], #32]\n\t"
        "ldp q4, q5, [%[f], #64]\n\t"
        "ldp q11, q12, [%[g], #64]\n\t"
        "and v29.16b, v0.16b, v7.16b\n\t"
        "mov v16.16b, v29.16b\n\t"
        "mov v22.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v8.16b\n\t"
        "and v30.16b, v1.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "mov v17.16b, v29.16b\n\t"
        "mov v23.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v9.16b\n\t"
        "and v30.16b, v1.16b, v8.16b\n\t"
        "and v31.16b, v2.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "mov v18.16b, v29.16b\n\t"
        "mov v24.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v10.16b\n\t"
        "and v30.16b, v1.16b, v9.16b\n\t"
        "and v31.16b, v2.16b, v8.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v3.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "mov v19.16b, v29.16b\n\t"
        "mov v25.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v11.16b\n\t"
        "and v30.16b, v1.16b, v10.16b\n\t"
        "and v31.16b, v2.16b, v9.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v3.16b, v8.16b\n\t"
        "and v31.16b, v4.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "mov v20.16b, v29.16b\n\t"
        "mov v26.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v12.16b\n\t"
        "and v30.16b, v1.16b, v11.16b\n\t"
        "and v31.16b, v2.16b, v10.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v3.16b, v9.16b\n\t"
        "and v31.16b, v4.16b, v8.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v5.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "mov v21.16b, v29.16b\n\t"
        "mov v27.16b, v29.16b\n\t"
        "and v29.16b, v1.16b, v12.16b\n\t"
        "and v30.16b, v2.16b, v11.16b\n\t"
        "and v31.16b, v3.16b, v10.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v4.16b, v9.16b\n\t"
        "and v31.16b, v5.16b, v8.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "mov v28.16b, v29.16b\n\t"
        "and v29.16b, v2.16b, v12.16b\n\t"
        "and v30.16b, v3.16b, v11.16b\n\t"
        "and v31.16b, v4.16b, v10.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v5.16b, v9.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v16.16b, v16.16b, v29.16b\n\t"
        "eor v17.16b, v17.16b, v29.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v23.16b, v23.16b, v29.16b\n\t"
        "and v29.16b, v3.16b, v12.16b\n\t"
        "and v30.16b, v4.16b, v11.16b\n\t"
        "and v31.16b, v5.16b, v10.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "eor v17.16b, v17.16b, v29.16b\n\t"
        "eor v18.16b, v18.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "eor v24.16b, v24.16b, v29.16b\n\t"
        "and v29.16b, v4.16b, v12.16b\n\t"
        "and v30.16b, v5.16b, v11.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v18.16b, v18.16b, v29.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "eor v25.16b, v25.16b, v29.16b\n\t"
        "and v29.16b, v5.16b, v12.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "eor v23.16b, v23.16b, v29.16b\n\t"
        "eor v26.16b, v26.16b, v29.16b\n\t"
        "ldp q0, q1, [%[f], #96]\n\t"
        "ldp q7, q8, [%[g], #96]\n\t"
        "ldp q2, q3, [%[f], #128]\n\t"
        "ldp q9, q10, [%[g], #128]\n\t"
        "ldp q4, q5, [%[f], #160]\n\t"
        "ldp q11, q12, [%[g], #160]\n\t"
        "ldr q6, [%[f], #192]\n\t"
        "ldr q13, [%[g], #192]\n\t"
        "and v29.16b, v0.16b, v7.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "eor v28.16b, v28.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v8.16b\n\t"
        "and v30.16b, v1.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v16.16b, v16.16b, v29.16b\n\t"
        "eor v17.16b, v17.16b, v29.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v23.16b, v23.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v9.16b\n\t"
        "and v30.16b, v1.16b, v8.16b\n\t"
        "and v31.16b, v2.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "eor v17.16b, v17.16b, v29.16b\n\t"
        "eor v18.16b, v18.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "eor v24.16b, v24.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v10.16b\n\t"
        "and v30.16b, v1.16b, v9.16b\n\t"
        "and v31.16b, v2.16b, v8.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v3.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v18.16b, v18.16b, v29.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "eor v25.16b, v25.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v11.16b\n\t"
        "and v30.16b, v1.16b, v10.16b\n\t"
        "and v31.16b, v2.16b, v9.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v3.16b, v8.16b\n\t"
        "and v31.16b, v4.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "eor v23.16b, v23.16b, v29.16b\n\t"
        "eor v26.16b, v26.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v12.16b\n\t"
        "and v30.16b, v1.16b, v11.16b\n\t"
        "and v31.16b, v2.16b, v10.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v3.16b, v9.16b\n\t"
        "and v31.16b, v4.16b, v8.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v5.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "eor v23.16b, v23.16b, v29.16b\n\t"
        "eor v24.16b, v24.16b, v29.16b\n\t"
        "eor v27.16b, v27.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v13.16b\n\t"
        "and v30.16b, v1.16b, v12.16b\n\t"
        "and v31.16b, v2.16b, v11.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v3.16b, v10.16b\n\t"
        "and v31.16b, v4.16b, v9.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v5.16b, v8.16b\n\t"
        "and v31.16b, v6.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "eor v24.16b, v24.16b, v29.16b\n\t"
        "eor v25.16b, v25.16b, v29.16b\n\t"
        "eor v28.16b, v28.16b, v29.16b\n\t"
        "and v29.16b, v1.16b, v13.16b\n\t"
        "and v30.16b, v2.16b, v12.16b\n\t"
        "and v31.16b, v3.16b, v11.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v4.16b, v10.16b\n\t"
        "and v31.16b, v5.16b, v9.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v6.16b, v8.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v16.16b, v16.16b, v29.16b\n\t"
        "eor v17.16b, v17.16b, v29.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "eor v23.16b, v23.16b, v29.16b\n\t"
        "eor v25.16b, v25.16b, v29.16b\n\t"
        "eor v26.16b, v26.16b, v29.16b\n\t"
        "and v29.16b, v2.16b, v13.16b\n\t"
        "and v30.16b, v3.16b, v12.16b\n\t"
        "and v31.16b, v4.16b, v11.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v5.16b, v10.16b\n\t"
        "and v31.16b, v6.16b, v9.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "eor v17.16b, v17.16b, v29.16b\n\t"
        "eor v18.16b, v18.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "eor v23.16b, v23.16b, v29.16b\n\t"
        "eor v24.16b, v24.16b, v29.16b\n\t"
        "eor v26.16b, v26.16b, v29.16b\n\t"
        "eor v27.16b, v27.16b, v29.16b\n\t"
        "and v29.16b, v3.16b, v13.16b\n\t"
        "and v30.16b, v4.16b, v12.16b\n\t"
        "and v31.16b, v5.16b, v11.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v6.16b, v10.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v18.16b, v18.16b, v29.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "eor v24.16b, v24.16b, v29.16b\n\t"
        "eor v25.16b, v25.16b, v29.16b\n\t"
        "eor v27.16b, v27.16b, v29.16b\n\t"
        "eor v28.16b, v28.16b, v29.16b\n\t"
        "and v29.16b, v4.16b, v13.16b\n\t"
        "and v30.16b, v5.16b, v12.16b\n\t"
        "and v31.16b, v6.16b, v11.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "eor v16.16b, v16.16b, v29.16b\n\t"
        "eor v17.16b, v17.16b, v29.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "eor v23.16b, v23.16b, v29.16b\n\t"
        "eor v25.16b, v25.16b, v29.16b\n\t"
        "eor v26.16b, v26.16b, v29.16b\n\t"
        "eor v28.16b, v28.16b, v29.16b\n\t"
        "and v29.16b, v5.16b, v13.16b\n\t"
        "and v30.16b, v6.16b, v12.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v16.16b, v16.16b, v29.16b\n\t"
        "eor v18.16b, v18.16b, v29.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v23.16b, v23.16b, v29.16b\n\t"
        "eor v24.16b, v24.16b, v29.16b\n\t"
        "eor v26.16b, v26.16b, v29.16b\n\t"
        "eor v27.16b, v27.16b, v29.16b\n\t"
        "and v29.16b, v6.16b, v13.16b\n\t"
        "eor v17.16b, v17.16b, v29.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "eor v24.16b, v24.16b, v29.16b\n\t"
        "eor v25.16b, v25.16b, v29.16b\n\t"
        "eor v27.16b, v27.16b, v29.16b\n\t"
        "eor v28.16b, v28.16b, v29.16b\n\t"
        "ldp q30, q31, [%[f], #0]\n\t"
        "eor v0.16b, v0.16b, v30.16b\n\t"
        "eor v1.16b, v1.16b, v31.16b\n\t"
        "ldp q30, q31, [%[g], #0]\n\t"
        "eor v7.16b, v7.16b, v30.16b\n\t"
        "eor v8.16b, v8.16b, v31.16b\n\t"
        "ldp q30, q31, [%[f], #32]\n\t"
        "eor v2.16b, v2.16b, v30.16b\n\t"
        "eor v3.16b, v3.16b, v31.16b\n\t"
        "ldp q30, q31, [%[g], #32]\n\t"
        "eor v9.16b, v9.16b, v30.16b\n\t"
        "eor v10.16b, v10.16b, v31.16b\n\t"
        "ldp q30, q31, [%[f], #64]\n\t"
        "eor v4.16b, v4.16b, v30.16b\n\t"
        "eor v5.16b, v5.16b, v31.16b\n\t"
        "ldp q30, q31, [%[g], #64]\n\t"
        "eor v11.16b, v11.16b, v30.16b\n\t"
        "eor v12.16b, v12.16b, v31.16b\n\t"
        "and v29.16b, v0.16b, v7.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v8.16b\n\t"
        "and v30.16b, v1.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v23.16b, v23.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v9.16b\n\t"
        "and v30.16b, v1.16b, v8.16b\n\t"
        "and v31.16b, v2.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "eor v24.16b, v24.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v10.16b\n\t"
        "and v30.16b, v1.16b, v9.16b\n\t"
        "and v31.16b, v2.16b, v8.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v3.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v25.16b, v25.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v11.16b\n\t"
        "and v30.16b, v1.16b, v10.16b\n\t"
        "and v31.16b, v2.16b, v9.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v3.16b, v8.16b\n\t"
        "and v31.16b, v4.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "eor v26.16b, v26.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v12.16b\n\t"
        "and v30.16b, v1.16b, v11.16b\n\t"
        "and v31.16b, v2.16b, v10.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v3.16b, v9.16b\n\t"
        "and v31.16b, v4.16b, v8.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v5.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v27.16b, v27.16b, v29.16b\n\t"
        "and v29.16b, v0.16b, v13.16b\n\t"
        "and v30.16b, v1.16b, v12.16b\n\t"
        "and v31.16b, v2.16b, v11.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v3.16b, v10.16b\n\t"
        "and v31.16b, v4.16b, v9.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v5.16b, v8.16b\n\t"
        "and v31.16b, v6.16b, v7.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "eor v28.16b, v28.16b, v29.16b\n\t"
        "and v29.16b, v1.16b, v13.16b\n\t"
        "and v30.16b, v2.16b, v12.16b\n\t"
        "and v31.16b, v3.16b, v11.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v4.16b, v10.16b\n\t"
        "and v31.16b, v5.16b, v9.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v6.16b, v8.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v16.16b, v16.16b, v29.16b\n\t"
        "eor v17.16b, v17.16b, v29.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "and v29.16b, v2.16b, v13.16b\n\t"
        "and v30.16b, v3.16b, v12.16b\n\t"
        "and v31.16b, v4.16b, v11.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v5.16b, v10.16b\n\t"
        "and v31.16b, v6.16b, v9.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "eor v17.16b, v17.16b, v29.16b\n\t"
        "eor v18.16b, v18.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "and v29.16b, v3.16b, v13.16b\n\t"
        "and v30.16b, v4.16b, v12.16b\n\t"
        "and v31.16b, v5.16b, v11.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "and v30.16b, v6.16b, v10.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v18.16b, v18.16b, v29.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "and v29.16b, v4.16b, v13.16b\n\t"
        "and v30.16b, v5.16b, v12.16b\n\t"
        "and v31.16b, v6.16b, v11.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v29.16b, v29.16b, v31.16b\n\t"
        "eor v19.16b, v19.16b, v29.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "eor v23.16b, v23.16b, v29.16b\n\t"
        "and v29.16b, v5.16b, v13.16b\n\t"
        "and v30.16b, v6.16b, v12.16b\n\t"
        "eor v29.16b, v29.16b, v30.16b\n\t"
        "eor v20.16b, v20.16b, v29.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "eor v23.16b, v23.16b, v29.16b\n\t"
        "eor v24.16b, v24.16b, v29.16b\n\t"
        "and v29.16b, v6.16b, v13.16b\n\t"
        "eor v21.16b, v21.16b, v29.16b\n\t"
        "eor v22.16b, v22.16b, v29.16b\n\t"
        "eor v24.16b, v24.16b, v29.16b\n\t"
        "eor v25.16b, v25.16b, v29.16b\n\t"
        "stp q16, q17, [%[h], #0]\n\t"
        "stp q18, q19, [%[h], #32]\n\t"
        "stp q20, q21, [%[h], #64]\n\t"
        "stp q22, q23, [%[h], #96]\n\t"
        "stp q24, q25, [%[h], #128]\n\t"
        "stp q26, q27, [%[h], #160]\n\t"
        "str q28, [%[h], #192]\n\t"
        :
        : [h] "r"(h), [f] "r"(f), [g] "r"(g)
        : "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"
    );
}

void vec128_sq(vec128 *out, const vec128 *in)
{
    vec128 i0 = in[0], i1 = in[1], i2 = in[2], i3 = in[3], i4 = in[4];
    vec128 i5 = in[5], i6 = in[6], i7 = in[7], i8 = in[8], i9 = in[9];
    vec128 i10 = in[10], i11 = in[11], i12 = in[12];
    vec128 t = veorq_u64(i11, i12);

    out[0]  = veorq_u64(i0, i11);
    out[1]  = veorq_u64(i7, t);
    out[2]  = veorq_u64(i1, i7);
    out[3]  = veorq_u64(i8, t);
    out[4]  = veorq_u64(veorq_u64(i2, i7), veorq_u64(i8, t));
    out[5]  = veorq_u64(i7, i9);
    out[6]  = veorq_u64(veorq_u64(i3, i8), veorq_u64(i9, i12));
    out[7]  = veorq_u64(i8, i10);
    out[8]  = veorq_u64(veorq_u64(i4, i9), i10);
    out[9]  = veorq_u64(i9, i11);
    out[10] = veorq_u64(veorq_u64(i5, i10), i11);
    out[11] = veorq_u64(i10, i12);
    out[12] = veorq_u64(i6, t);
}

void vec128_inv(vec128 *out, const vec128 *in)
{
    vec128 tmp_11[GFBITS];
    vec128 tmp_1111[GFBITS];

    vec128_copy(out, in);

    vec128_sq(out, out);
    vec128_mul(tmp_11, out, in); /* ^11 */

    vec128_sq(out, tmp_11);
    vec128_sq(out, out);
    vec128_mul(tmp_1111, out, tmp_11); /* ^1111 */

    vec128_sq(out, tmp_1111);
    vec128_sq(out, out);
    vec128_sq(out, out);
    vec128_sq(out, out);
    vec128_mul(out, out, tmp_1111); /* ^11111111 */

    vec128_sq(out, out);
    vec128_sq(out, out);
    vec128_sq(out, out);
    vec128_sq(out, out);
    vec128_mul(out, out, tmp_1111); /* ^111111111111 */

    vec128_sq(out, out); /* ^1111111111110 */
}

void vec128_mul_GF(vec128 out[GFBITS], vec128 v[GFBITS], gf a[SYS_T])
{
    int i, j;
    uint64_t buf[GFBITS][4];
    vec128 prod[GFBITS];
    uint64_t p[GFBITS];

    for (i = 0; i < GFBITS; i++) {
        buf[i][0] = 0;
        buf[i][1] = 0;
        buf[i][2] = 0;
        buf[i][3] = 0;
    }

    for (i = SYS_T - 1; i >= 0; i--) {
        for (j = 0; j < GFBITS; j++) {
            buf[j][3] <<= 1;
            buf[j][3] |= crypto_uint64_topbit_01(buf[j][2]);
            buf[j][2] <<= 1;
            buf[j][2] |= crypto_uint64_topbit_01(buf[j][1]);
            buf[j][1] <<= 1;
            buf[j][1] |= crypto_uint64_topbit_01(buf[j][0]);
            buf[j][0] <<= 1;
        }
        vec128_mul_gf(prod, v, a[i]);
        for (j = 0; j < GFBITS; j++) {
            buf[j][0] ^= vec128_extract(prod[j], 0);
            buf[j][1] ^= vec128_extract(prod[j], 1);
        }
    }

    /* Reduction modulo y^128 + y^7 + y^2 + y + 1 */
    for (i = 0; i < GFBITS; i++) {
        p[i] = buf[i][3];
        buf[i][2] ^= p[i] >> (SYS_T - 7 - 64);
        buf[i][1] ^= p[i] << (64 - (SYS_T - 7 - 64));
        buf[i][2] ^= p[i] >> (SYS_T - 2 - 64);
        buf[i][1] ^= p[i] << (64 - (SYS_T - 2 - 64));
        buf[i][2] ^= p[i] >> (SYS_T - 1 - 64);
        buf[i][1] ^= p[i] << (64 - (SYS_T - 1 - 64));
        buf[i][1] ^= p[i];
    }

    for (i = 0; i < GFBITS; i++) {
        p[i] = buf[i][2];
        buf[i][1] ^= p[i] >> (SYS_T - 7 - 64);
        buf[i][0] ^= p[i] << (64 - (SYS_T - 7 - 64));
        buf[i][1] ^= p[i] >> (SYS_T - 2 - 64);
        buf[i][0] ^= p[i] << (64 - (SYS_T - 2 - 64));
        buf[i][1] ^= p[i] >> (SYS_T - 1 - 64);
        buf[i][0] ^= p[i] << (64 - (SYS_T - 1 - 64));
        buf[i][0] ^= p[i];
    }

    for (i = 0; i < GFBITS; i++)
        out[i] = vec128_set2x(buf[i][0], buf[i][1]);
}
