#if !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__)
#error "Classic McEliece avx512 requires AVX-512F + VL + DQ + BW"
#endif
#include "operations.h"
#include "mceliece_kem_common.h"

int operation_enc(unsigned char *c, unsigned char *key, const unsigned char *pk) {
    unsigned char e[SYS_N / 8];
    unsigned char one_ec[1 + SYS_N / 8 + SYND_BYTES];
    one_ec[0] = 1;
    pke_encrypt(c, pk, e);
    memcpy(one_ec + 1, e, SYS_N / 8);
    memcpy(one_ec + 1 + SYS_N / 8, c, SYND_BYTES);
    crypto_hash_32b(key, one_ec, sizeof(one_ec));
    return 0;
}
