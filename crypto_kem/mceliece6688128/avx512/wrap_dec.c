#include "crypto_kem.h"
#include "operations.h"
int crypto_kem_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk) {
    return operation_dec(k, c, sk);
}
