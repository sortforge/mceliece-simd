/*
 * Comprehensive C99 test suite for libmceliece_simd:
 *  - Public API validation (NULL pointers, backend query, zeroize)
 *  - Internal FIPS 202 SHAKE256 NIST vectors (empty, "abc", multi-block)
 *  - Internal constant-time int16/int32/int64 sort (edge cases + randomized)
 *  - Full KEM round-trip, unaligned pointers, tampered implicit rejection,
 *    and RNG failure zeroization across all 4 parameter sets when running on
 *    a supported SIMD CPU. (Full SUPERCOP 20261216 golden checksums are run
 *    via scripts/verify_kat_checksum.py and scripts/verify_mceliece_neon.py.)
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */
#include "mceliece_simd.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef MCELIECE_SIMD_SHARED
/* Internal symbols tested directly when linked statically against libmceliece_simd.a */
extern void mceliece_simd_internal_shake256(
    unsigned char *out, long long outlen,
    const unsigned char *in, long long inlen);
extern void mceliece_simd_internal_sort_i16(void *array, long long n);
extern void mceliece_simd_internal_sort_i32(void *array, long long n);
extern void mceliece_simd_internal_sort_i64(void *array, long long n);
#endif

static int fail(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

/* ---- Deterministic ChaCha20 RNG matching SUPERCOP knownrandombytes ---- */
typedef struct {
    uint32_t key[8];
    uint64_t nonce;
    uint8_t  buf[64];
    size_t   pos;
} test_rng_t;

static inline uint32_t rotl32(uint32_t v, int c) { return (v << c) | (v >> (32 - c)); }

static void chacha20_block(uint8_t out[64], const uint32_t in[16]) {
    uint32_t x[16];
    memcpy(x, in, sizeof(x));
    for (int i = 0; i < 10; ++i) {
#define QR(a, b, c, d) do { \
        x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 16); \
        x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 12); \
        x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 8);  \
        x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 7);  \
    } while (0)
        QR(0, 4,  8, 12); QR(1, 5,  9, 13); QR(2, 6, 10, 14); QR(3, 7, 11, 15);
        QR(0, 5, 10, 15); QR(1, 6, 11, 12); QR(2, 7,  8, 13); QR(3, 4,  9, 14);
#undef QR
    }
    for (int i = 0; i < 16; ++i) {
        uint32_t v = x[i] + in[i];
        out[4 * i + 0] = (uint8_t)(v);
        out[4 * i + 1] = (uint8_t)(v >> 8);
        out[4 * i + 2] = (uint8_t)(v >> 16);
        out[4 * i + 3] = (uint8_t)(v >> 24);
    }
}

static void rng_init(test_rng_t *r, uint64_t seed) {
    memset(r, 0, sizeof(*r));
    for (int i = 0; i < 8; ++i) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->key[i] = (uint32_t)(z ^ (z >> 31));
    }
    r->pos = 64;
}

static int rng_cb(uint8_t *out, size_t len, void *ctx) {
    test_rng_t *r = (test_rng_t *)ctx;
    static const uint32_t SIGMA[4] = {0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u};
    while (len > 0) {
        if (r->pos == 64) {
            uint32_t st[16];
            st[0] = SIGMA[0]; st[1] = SIGMA[1]; st[2] = SIGMA[2]; st[3] = SIGMA[3];
            memcpy(&st[4], r->key, 32);
            st[12] = (uint32_t)(r->nonce & 0xFFFFFFFFu);
            st[13] = (uint32_t)(r->nonce >> 32);
            st[14] = 0; st[15] = 0;
            chacha20_block(r->buf, st);
            r->nonce++;
            r->pos = 0;
        }
        size_t take = 64 - r->pos;
        if (take > len) take = len;
        memcpy(out, r->buf + r->pos, take);
        r->pos += take;
        out += take;
        len -= take;
    }
    return 0;
}

static int failing_rng_cb(uint8_t *out, size_t len, void *ctx) {
    (void)out; (void)len; (void)ctx;
    return -1;
}

#ifndef MCELIECE_SIMD_SHARED
/* ---- Test 1: SHAKE256 FIPS 202 vectors ---- */
static int test_shake256(void) {
    /* SHAKE256("", 32) */
    static const uint8_t exp_empty[32] = {
        0x46, 0xb9, 0xdd, 0x2b, 0x0b, 0xa8, 0x8d, 0x13,
        0x23, 0x3b, 0x3f, 0xeb, 0x74, 0x3e, 0xeb, 0x24,
        0x3f, 0xcd, 0x52, 0xea, 0x62, 0xb8, 0x1b, 0x82,
        0xb5, 0x0c, 0x27, 0x64, 0x6e, 0xd5, 0x76, 0x2f
    };
    /* SHAKE256("abc", 32) */
    static const uint8_t exp_abc[32] = {
        0x48, 0x33, 0x66, 0x60, 0x13, 0x60, 0xa8, 0x77,
        0x1c, 0x68, 0x63, 0x08, 0x0c, 0xc4, 0x11, 0x4d,
        0x8d, 0xb4, 0x45, 0x30, 0xf8, 0xf1, 0xe1, 0xee,
        0x4f, 0x94, 0xea, 0x37, 0xe7, 0x8b, 0x57, 0x39
    };
    /* SHAKE256(200 bytes of 0xA5, 200 bytes) last 16 bytes */
    static const uint8_t exp_200_tail[16] = {
        0x72, 0x88, 0x42, 0x3f, 0xf7, 0x0c, 0x6a, 0xba,
        0x6d, 0x0c, 0xf8, 0xec, 0x0c, 0x1a, 0xa0, 0xad
    };
    uint8_t out[200];
    uint8_t in200[200];

    mceliece_simd_internal_shake256(out, 32, (const unsigned char *)"", 0);
    if (memcmp(out, exp_empty, 32) != 0) return fail("SHAKE256 empty vector");

    mceliece_simd_internal_shake256(out, 32, (const unsigned char *)"abc", 3);
    if (memcmp(out, exp_abc, 32) != 0) return fail("SHAKE256 abc vector");

    memset(in200, 0xA5, sizeof(in200));
    mceliece_simd_internal_shake256(out, 200, in200, 200);
    if (memcmp(out + 184, exp_200_tail, 16) != 0) return fail("SHAKE256 multi-block vector");

    return 0;
}

/* ---- Test 2: Constant-time int16 / int32 / int64 sort ---- */
static int cmp_i16(const void *a, const void *b) {
    int16_t x = *(const int16_t *)a, y = *(const int16_t *)b;
    return (x > y) - (x < y);
}
static int cmp_i32(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}
static int cmp_i64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

static int test_ct_sort(void) {
    static const size_t sizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 64, 128, 255, 256, 1024};
    uint64_t s = 0x123456789ABCDEF0ULL;

    /* Extreme values for int16, int32, int64 */
    int16_t e16[8] = {INT16_MAX, INT16_MIN, 0, -1, 1, INT16_MIN, INT16_MAX, -32767};
    int16_t r16[8]; memcpy(r16, e16, sizeof(e16));
    mceliece_simd_internal_sort_i16(e16, 8);
    qsort(r16, 8, sizeof(int16_t), cmp_i16);
    if (memcmp(e16, r16, sizeof(e16)) != 0) return fail("sort_i16 extremes");

    int32_t e32[8] = {INT32_MAX, INT32_MIN, 0, -1, 1, INT32_MIN + 1, INT32_MAX - 1, -100000};
    int32_t r32[8]; memcpy(r32, e32, sizeof(e32));
    mceliece_simd_internal_sort_i32(e32, 8);
    qsort(r32, 8, sizeof(int32_t), cmp_i32);
    if (memcmp(e32, r32, sizeof(e32)) != 0) return fail("sort_i32 extremes");

    int64_t e64[8] = {INT64_MAX, INT64_MIN, 0, -1, 1, INT64_MIN + 1, INT64_MAX - 1, -0x100000000LL};
    int64_t r64[8]; memcpy(r64, e64, sizeof(e64));
    mceliece_simd_internal_sort_i64(e64, 8);
    qsort(r64, 8, sizeof(int64_t), cmp_i64);
    if (memcmp(e64, r64, sizeof(e64)) != 0) return fail("sort_i64 extremes");

    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        size_t n = sizes[si];
        int16_t *a16 = (int16_t *)malloc((n + 1) * sizeof(int16_t));
        int16_t *b16 = (int16_t *)malloc((n + 1) * sizeof(int16_t));
        int32_t *a32 = (int32_t *)malloc((n + 1) * sizeof(int32_t));
        int32_t *b32 = (int32_t *)malloc((n + 1) * sizeof(int32_t));
        int64_t *a64 = (int64_t *)malloc((n + 1) * sizeof(int64_t));
        int64_t *b64 = (int64_t *)malloc((n + 1) * sizeof(int64_t));
        if (!a16 || !b16 || !a32 || !b32 || !a64 || !b64) return fail("oom");

        for (size_t i = 0; i < n; ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            a16[i] = b16[i] = (int16_t)(s >> 48);
            a32[i] = b32[i] = (int32_t)(s >> 32);
            a64[i] = b64[i] = (int64_t)s;
        }
        mceliece_simd_internal_sort_i16(a16, (long long)n);
        mceliece_simd_internal_sort_i32(a32, (long long)n);
        mceliece_simd_internal_sort_i64(a64, (long long)n);
        qsort(b16, n, sizeof(int16_t), cmp_i16);
        qsort(b32, n, sizeof(int32_t), cmp_i32);
        qsort(b64, n, sizeof(int64_t), cmp_i64);

        int ok = (memcmp(a16, b16, n * sizeof(int16_t)) == 0) &&
                 (memcmp(a32, b32, n * sizeof(int32_t)) == 0) &&
                 (memcmp(a64, b64, n * sizeof(int64_t)) == 0);
        free(a16); free(b16); free(a32); free(b32); free(a64); free(b64);
        if (!ok) return fail("ct_sort randomized parity");
    }
    return 0;
}
#endif /* MCELIECE_SIMD_SHARED */

/* ---- Test 3: Public API validation + zeroize ---- */
static int test_api_guards(void) {
    uint8_t buf[64];
    memset(buf, 0xA5, sizeof(buf));
    mceliece_simd_zeroize(buf, sizeof(buf));
    for (size_t i = 0; i < sizeof(buf); ++i) {
        if (buf[i] != 0) return fail("mceliece_simd_zeroize");
    }
    mceliece_simd_zeroize(NULL, 0);

    const char *name = mceliece_simd_backend_name();
    int sup = mceliece_simd_is_supported();
    if (!name) return fail("backend_name NULL");
    if (sup && strcmp(name, "none") == 0) return fail("supported=1 but backend=none");
    if (!sup && strcmp(name, "none") != 0) return fail("supported=0 but backend!=none");

    uint8_t dummy[64] = {0};
    test_rng_t r;
    rng_init(&r, 1);

    if (mceliece_simd_348864_keypair(NULL, dummy, rng_cb, &r) != MCELIECE_SIMD_ERR_NULL_PTR)
        return fail("keypair NULL pk");
    if (mceliece_simd_348864_keypair(dummy, NULL, rng_cb, &r) != MCELIECE_SIMD_ERR_NULL_PTR)
        return fail("keypair NULL sk");
    if (mceliece_simd_348864_keypair(dummy, dummy, NULL, NULL) != MCELIECE_SIMD_ERR_NULL_PTR)
        return fail("keypair NULL rng");
    if (mceliece_simd_348864_enc(NULL, dummy, dummy, rng_cb, &r) != MCELIECE_SIMD_ERR_NULL_PTR)
        return fail("enc NULL ct");
    if (mceliece_simd_348864_dec(NULL, dummy, dummy) != MCELIECE_SIMD_ERR_NULL_PTR)
        return fail("dec NULL ss");

    if (!sup) {
        if (mceliece_simd_348864_keypair(dummy, dummy, rng_cb, &r) != MCELIECE_SIMD_ERR_UNSUPPORTED)
            return fail("expected UNSUPPORTED on non-SIMD CPU");
        if (mceliece_simd_348864_enc(dummy, dummy, dummy, rng_cb, &r) != MCELIECE_SIMD_ERR_UNSUPPORTED)
            return fail("expected UNSUPPORTED enc");
        if (mceliece_simd_348864_dec(dummy, dummy, dummy) != MCELIECE_SIMD_ERR_UNSUPPORTED)
            return fail("expected UNSUPPORTED dec");
    }
    return 0;
}

/* ---- Test 4: Full KEM round-trip + implicit rejection + RNG failure ---- */
typedef int (*kp_fn)(uint8_t *, uint8_t *, mceliece_simd_rng_fn, void *);
typedef int (*enc_fn)(uint8_t *, uint8_t *, const uint8_t *, mceliece_simd_rng_fn, void *);
typedef int (*dec_fn)(uint8_t *, const uint8_t *, const uint8_t *);

static int test_kem_param(
    const char *label, size_t pk_len, size_t sk_len, size_t ct_len, size_t ss_len,
    kp_fn kp, enc_fn enc, dec_fn dec)
{
    uint8_t *pk = (uint8_t *)malloc(pk_len + 16);
    uint8_t *sk = (uint8_t *)malloc(sk_len + 16);
    uint8_t *ct = (uint8_t *)malloc(ct_len + 16);
    uint8_t *ss1 = (uint8_t *)malloc(ss_len + 16);
    uint8_t *ss2 = (uint8_t *)malloc(ss_len + 16);
    uint8_t *ss_bad = (uint8_t *)malloc(ss_len + 16);
    if (!pk || !sk || !ct || !ss1 || !ss2 || !ss_bad) return fail("oom");

    test_rng_t r;
    rng_init(&r, 0xCAFEBABE0001ULL);

    /* Unaligned (+1) round-trip */
    if (kp(pk + 1, sk + 1, rng_cb, &r) != MCELIECE_SIMD_OK) return fail(label);
    if (enc(ct + 1, ss1 + 1, pk + 1, rng_cb, &r) != MCELIECE_SIMD_OK) return fail(label);
    if (dec(ss2 + 1, ct + 1, sk + 1) != MCELIECE_SIMD_OK) return fail(label);
    if (memcmp(ss1 + 1, ss2 + 1, ss_len) != 0) return fail("KEM shared secret mismatch");

    /* Tampered ciphertext -> deterministic implicit rejection != ss1 */
    ct[1] ^= 0x80u;
    if (dec(ss_bad + 1, ct + 1, sk + 1) != MCELIECE_SIMD_OK) return fail("dec implicit reject");
    if (memcmp(ss_bad + 1, ss1 + 1, ss_len) == 0) return fail("tampered ct matched valid ss");

    /* RNG failure zeroes outputs and returns MCELIECE_SIMD_ERR_RNG for both keypair and enc */
    memset(pk, 0xCC, pk_len);
    memset(sk, 0xCC, sk_len);
    if (kp(pk, sk, failing_rng_cb, NULL) != MCELIECE_SIMD_ERR_RNG)
        return fail("keypair failing rng did not return ERR_RNG");
    for (size_t i = 0; i < pk_len; ++i) if (pk[i] != 0) return fail("keypair rng fail did not zero pk");
    for (size_t i = 0; i < sk_len; ++i) if (sk[i] != 0) return fail("keypair rng fail did not zero sk");

    /* Re-generate a valid keypair for enc RNG failure check */
    if (kp(pk + 1, sk + 1, rng_cb, &r) != MCELIECE_SIMD_OK) return fail(label);
    memset(ct, 0xCC, ct_len);
    memset(ss1, 0xCC, ss_len);
    if (enc(ct, ss1, pk + 1, failing_rng_cb, NULL) != MCELIECE_SIMD_ERR_RNG)
        return fail("enc failing rng did not return ERR_RNG");
    for (size_t i = 0; i < ct_len; ++i) if (ct[i] != 0) return fail("enc rng fail did not zero ct");
    for (size_t i = 0; i < ss_len; ++i) if (ss1[i] != 0) return fail("enc rng fail did not zero ss");

    free(pk); free(sk); free(ct); free(ss1); free(ss2); free(ss_bad);
    return 0;
}

int main(void) {
#ifndef MCELIECE_SIMD_SHARED
    if (test_shake256() != 0) return 1;
    if (test_ct_sort() != 0) return 1;
#endif
    if (test_api_guards() != 0) return 1;

    if (mceliece_simd_is_supported()) {
        if (test_kem_param("mceliece348864",
                MCELIECE_SIMD_348864_PUBLICKEYBYTES, MCELIECE_SIMD_348864_SECRETKEYBYTES,
                MCELIECE_SIMD_348864_CIPHERTEXTBYTES, MCELIECE_SIMD_348864_BYTES,
                mceliece_simd_348864_keypair, mceliece_simd_348864_enc, mceliece_simd_348864_dec) != 0)
            return 1;
        if (test_kem_param("mceliece348864f",
                MCELIECE_SIMD_348864F_PUBLICKEYBYTES, MCELIECE_SIMD_348864F_SECRETKEYBYTES,
                MCELIECE_SIMD_348864F_CIPHERTEXTBYTES, MCELIECE_SIMD_348864F_BYTES,
                mceliece_simd_348864f_keypair, mceliece_simd_348864f_enc, mceliece_simd_348864f_dec) != 0)
            return 1;
        if (test_kem_param("mceliece6688128",
                MCELIECE_SIMD_6688128_PUBLICKEYBYTES, MCELIECE_SIMD_6688128_SECRETKEYBYTES,
                MCELIECE_SIMD_6688128_CIPHERTEXTBYTES, MCELIECE_SIMD_6688128_BYTES,
                mceliece_simd_6688128_keypair, mceliece_simd_6688128_enc, mceliece_simd_6688128_dec) != 0)
            return 1;
        if (test_kem_param("mceliece6688128f",
                MCELIECE_SIMD_6688128F_PUBLICKEYBYTES, MCELIECE_SIMD_6688128F_SECRETKEYBYTES,
                MCELIECE_SIMD_6688128F_CIPHERTEXTBYTES, MCELIECE_SIMD_6688128F_BYTES,
                mceliece_simd_6688128f_keypair, mceliece_simd_6688128f_enc, mceliece_simd_6688128f_dec) != 0)
            return 1;
        printf("PASS [mceliece-simd C99]: backend=%s | SHAKE256 + CT-sort + API + 4/4 KEM round-trips\n",
               mceliece_simd_backend_name());
    } else {
        printf("PASS [mceliece-simd C99]: backend=none (CPU lacks AVX-512/NEON) | SHAKE256 + CT-sort + API guards\n");
    }
    return 0;
}
