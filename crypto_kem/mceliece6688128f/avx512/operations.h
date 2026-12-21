#ifndef OPERATIONS_H
#define OPERATIONS_H
#include <stdint.h>
#include "crypto_kem.h"
#ifndef CRYPTO_NAMESPACE
#define CRYPTO_NAMESPACE(s) mceliece6688128f_avx512_##s
#endif
#define operation_keypair          CRYPTO_NAMESPACE(operation_keypair)
#define operation_enc              CRYPTO_NAMESPACE(operation_enc)
#define operation_dec              CRYPTO_NAMESPACE(operation_dec)
#define pk_gen                     CRYPTO_NAMESPACE(pk_gen)
#define genpoly_gen                CRYPTO_NAMESPACE(genpoly_gen)
#define controlbitsfrompermutation CRYPTO_NAMESPACE(controlbitsfrompermutation)
#define apply_benes                CRYPTO_NAMESPACE(apply_benes)
#define pke_encrypt                CRYPTO_NAMESPACE(pke_encrypt)
#define pke_decrypt                CRYPTO_NAMESPACE(pke_decrypt)

void operation_keypair(unsigned char *pk, unsigned char *sk);
int  operation_enc(unsigned char *c, unsigned char *key, const unsigned char *pk);
int  operation_dec(unsigned char *key, const unsigned char *c, const unsigned char *sk);
int pk_gen(unsigned char *pk, const unsigned char *irr, uint32_t *perm, int16_t *pi, uint64_t *pivots);
int  genpoly_gen(uint16_t *out, uint16_t *f);
void controlbitsfrompermutation(unsigned char *out, const int16_t *pi, long long w, long long n);
void apply_benes(unsigned char *r, const unsigned char *cb, int rev);
void pke_encrypt(unsigned char *s, const unsigned char *pk, unsigned char *e);
int  pke_decrypt(unsigned char *e, const unsigned char *sk, const unsigned char *s);
#endif
