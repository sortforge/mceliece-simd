#ifndef ENCRYPT_H
#define ENCRYPT_H

#include "params.h"

#define pke_encrypt CRYPTO_NAMESPACE(pke_encrypt)

void pke_encrypt(unsigned char *s, const unsigned char *pk, unsigned char *e);

#endif
