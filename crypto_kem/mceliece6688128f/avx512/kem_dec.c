#if !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__)
#error "Classic McEliece avx512 requires AVX-512F + VL + DQ + BW"
#endif
#include "operations.h"
#include "mceliece_kem_common.h"

int operation_dec(unsigned char *key, const unsigned char *c, const unsigned char *sk) {
    int i;
    unsigned char e[SYS_N / 8];
    unsigned char preimage[1 + SYS_N / 8 + SYND_BYTES];
    const unsigned char *s = sk + 40 + IRR_BYTES + COND_BYTES;
    unsigned char ret_decrypt = (unsigned char)pke_decrypt(e, sk + 40, c);
    uint16_t m = ret_decrypt;
    m -= 1;
    m >>= 8;
    preimage[0] = (unsigned char)(m & 1u);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (i = 0; i < SYS_N / 8; i++) {
        preimage[1 + i] = (unsigned char)((~m & s[i]) | (m & e[i]));
    }
    memcpy(preimage + 1 + SYS_N / 8, c, SYND_BYTES);
    crypto_hash_32b(key, preimage, sizeof(preimage));
    return 0;
}
