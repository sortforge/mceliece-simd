/*
 * Runtime SIMD dispatch, thread-local RNG bridge, and public C99 API for mceliece-simd.
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */
#include "mceliece_simd.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_MSC_VER)
#  define MC_TLS __declspec(thread)
#else
#  define MC_TLS __thread
#endif

static MC_TLS mceliece_simd_rng_fn tls_rng = NULL;
static MC_TLS void *tls_rng_ctx = NULL;
static MC_TLS int tls_rng_failed = 0;

/* Internal bridge called by SUPERCOP KEM translation units via src/shim/randombytes.h. */
void mceliece_simd_internal_randombytes(unsigned char *out, unsigned long long outlen) {
    if (!tls_rng || tls_rng_failed) {
        tls_rng_failed = 1;
    } else if (tls_rng(out, (size_t)outlen, tls_rng_ctx) != 0) {
        tls_rng_failed = 1;
    }

    if (tls_rng_failed) {
        /*
         * Supply non-degenerate distinct 16-bit LE values so rejection-sampling loops
         * (encrypt gen_e and keypair) terminate promptly; the public API wrapper then
         * zeroes all output buffers and returns MCELIECE_SIMD_ERR_RNG.
         */
        unsigned long long i;
        for (i = 0; i + 1ULL < outlen; i += 2ULL) {
            uint16_t v = (uint16_t)((i >> 1) + 1ULL);
            out[i]     = (unsigned char)(v & 0xFFu);
            out[i + 1] = (unsigned char)((v >> 8) & 0x0Fu);
        }
        if (i < outlen) {
            out[i] = 0x5Au;
        }
    }
}

void mceliece_simd_zeroize(void *buf, size_t len) {
    volatile uint8_t *p = (volatile uint8_t *)buf;
    if (!buf) {
        return;
    }
    while (len-- > 0u) {
        *p++ = 0u;
    }
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("" : : "r"(buf) : "memory");
#endif
}

/* ---- Runtime SIMD feature detection ---- */

#if defined(MCELIECE_SIMD_ENABLE_AVX512)

#if defined(__GNUC__) || defined(__clang__)
#  include <cpuid.h>
static int cpu_has_avx512(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, NULL) < 7u) {
        return 0;
    }
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    /* POPCNT (bit 23) + OSXSAVE (bit 27) + AVX (bit 28) */
    const unsigned int need_ecx = (1u << 23) | (1u << 27) | (1u << 28);
    if ((ecx & need_ecx) != need_ecx) {
        return 0;
    }
    /* XGETBV(0): XMM (bit 1), YMM (bit 2), opmask (bit 5), ZMM_Hi256 (bit 6), Hi16_ZMM (bit 7) */
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    (void)xcr0_hi;
    if ((xcr0_lo & 0xE6u) != 0xE6u) {
        return 0;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    /* AVX2 (5), BMI2 (8), AVX512F (16), AVX512DQ (17), AVX512BW (30), AVX512VL (31) */
    const unsigned int need_ebx =
        (1u << 5) | (1u << 8) | (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    return (ebx & need_ebx) == need_ebx;
}
#else
static int cpu_has_avx512(void) {
    return 0;
}
#endif

extern void mceliece_simd_348864_avx512_operation_keypair(unsigned char *pk, unsigned char *sk);
extern int  mceliece_simd_348864_avx512_operation_enc(unsigned char *c, unsigned char *k, const unsigned char *pk);
extern int  mceliece_simd_348864_avx512_operation_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk);

extern void mceliece_simd_348864f_avx512_operation_keypair(unsigned char *pk, unsigned char *sk);
extern int  mceliece_simd_348864f_avx512_operation_enc(unsigned char *c, unsigned char *k, const unsigned char *pk);
extern int  mceliece_simd_348864f_avx512_operation_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk);

extern void mceliece_simd_6688128_avx512_operation_keypair(unsigned char *pk, unsigned char *sk);
extern int  mceliece_simd_6688128_avx512_operation_enc(unsigned char *c, unsigned char *k, const unsigned char *pk);
extern int  mceliece_simd_6688128_avx512_operation_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk);

extern void mceliece_simd_6688128f_avx512_operation_keypair(unsigned char *pk, unsigned char *sk);
extern int  mceliece_simd_6688128f_avx512_operation_enc(unsigned char *c, unsigned char *k, const unsigned char *pk);
extern int  mceliece_simd_6688128f_avx512_operation_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk);

#elif defined(MCELIECE_SIMD_ENABLE_NEON)

extern void mceliece_simd_348864_neon_operation_keypair(unsigned char *pk, unsigned char *sk);
extern int  mceliece_simd_348864_neon_operation_enc(unsigned char *c, unsigned char *k, const unsigned char *pk);
extern int  mceliece_simd_348864_neon_operation_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk);

extern void mceliece_simd_348864f_neon_operation_keypair(unsigned char *pk, unsigned char *sk);
extern int  mceliece_simd_348864f_neon_operation_enc(unsigned char *c, unsigned char *k, const unsigned char *pk);
extern int  mceliece_simd_348864f_neon_operation_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk);

extern void mceliece_simd_6688128_neon_operation_keypair(unsigned char *pk, unsigned char *sk);
extern int  mceliece_simd_6688128_neon_operation_enc(unsigned char *c, unsigned char *k, const unsigned char *pk);
extern int  mceliece_simd_6688128_neon_operation_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk);

extern void mceliece_simd_6688128f_neon_operation_keypair(unsigned char *pk, unsigned char *sk);
extern int  mceliece_simd_6688128f_neon_operation_enc(unsigned char *c, unsigned char *k, const unsigned char *pk);
extern int  mceliece_simd_6688128f_neon_operation_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk);

#endif

int mceliece_simd_is_supported(void) {
#if defined(MCELIECE_SIMD_ENABLE_AVX512)
    return cpu_has_avx512();
#elif defined(MCELIECE_SIMD_ENABLE_NEON)
    return 1;
#else
    return 0;
#endif
}

const char *mceliece_simd_backend_name(void) {
#if defined(MCELIECE_SIMD_ENABLE_AVX512)
    return cpu_has_avx512() ? "avx512" : "none";
#elif defined(MCELIECE_SIMD_ENABLE_NEON)
    return "neon";
#else
    return "none";
#endif
}

static int run_keypair(
    uint8_t *pk, size_t pk_len,
    uint8_t *sk, size_t sk_len,
    mceliece_simd_rng_fn rng, void *rng_ctx,
    void (*fn)(unsigned char *, unsigned char *))
{
    if (!pk || !sk || !rng) {
        return MCELIECE_SIMD_ERR_NULL_PTR;
    }
    if (!mceliece_simd_is_supported() || !fn) {
        return MCELIECE_SIMD_ERR_UNSUPPORTED;
    }
    tls_rng = rng;
    tls_rng_ctx = rng_ctx;
    tls_rng_failed = 0;
    fn(pk, sk);
    int failed = tls_rng_failed;
    tls_rng = NULL;
    tls_rng_ctx = NULL;
    tls_rng_failed = 0;
    if (failed) {
        mceliece_simd_zeroize(pk, pk_len);
        mceliece_simd_zeroize(sk, sk_len);
        return MCELIECE_SIMD_ERR_RNG;
    }
    return MCELIECE_SIMD_OK;
}

static int run_enc(
    uint8_t *ct, size_t ct_len,
    uint8_t *ss, size_t ss_len,
    const uint8_t *pk,
    mceliece_simd_rng_fn rng, void *rng_ctx,
    int (*fn)(unsigned char *, unsigned char *, const unsigned char *))
{
    if (!ct || !ss || !pk || !rng) {
        return MCELIECE_SIMD_ERR_NULL_PTR;
    }
    if (!mceliece_simd_is_supported() || !fn) {
        return MCELIECE_SIMD_ERR_UNSUPPORTED;
    }
    tls_rng = rng;
    tls_rng_ctx = rng_ctx;
    tls_rng_failed = 0;
    (void)fn(ct, ss, pk);
    int failed = tls_rng_failed;
    tls_rng = NULL;
    tls_rng_ctx = NULL;
    tls_rng_failed = 0;
    if (failed) {
        mceliece_simd_zeroize(ct, ct_len);
        mceliece_simd_zeroize(ss, ss_len);
        return MCELIECE_SIMD_ERR_RNG;
    }
    return MCELIECE_SIMD_OK;
}

static int run_dec(
    uint8_t *ss, const uint8_t *ct, const uint8_t *sk,
    int (*fn)(unsigned char *, const unsigned char *, const unsigned char *))
{
    if (!ss || !ct || !sk) {
        return MCELIECE_SIMD_ERR_NULL_PTR;
    }
    if (!mceliece_simd_is_supported() || !fn) {
        return MCELIECE_SIMD_ERR_UNSUPPORTED;
    }
    (void)fn(ss, ct, sk);
    return MCELIECE_SIMD_OK;
}

#if defined(MCELIECE_SIMD_ENABLE_AVX512)
#  define BACKEND_FN(P, OP) mceliece_simd_##P##_avx512_operation_##OP
#elif defined(MCELIECE_SIMD_ENABLE_NEON)
#  define BACKEND_FN(P, OP) mceliece_simd_##P##_neon_operation_##OP
#else
#  define BACKEND_FN(P, OP) NULL
#endif

#define DEFINE_PARAM_API(P, UP)                                                \
int mceliece_simd_##P##_keypair(                                               \
    uint8_t *pk, uint8_t *sk, mceliece_simd_rng_fn rng, void *rng_ctx) {       \
    return run_keypair(pk, MCELIECE_SIMD_##UP##_PUBLICKEYBYTES,                \
                       sk, MCELIECE_SIMD_##UP##_SECRETKEYBYTES,                \
                       rng, rng_ctx, BACKEND_FN(P, keypair));                  \
}                                                                              \
int mceliece_simd_##P##_enc(                                                   \
    uint8_t *ct, uint8_t *ss, const uint8_t *pk,                               \
    mceliece_simd_rng_fn rng, void *rng_ctx) {                                 \
    return run_enc(ct, MCELIECE_SIMD_##UP##_CIPHERTEXTBYTES,                   \
                   ss, MCELIECE_SIMD_##UP##_BYTES,                             \
                   pk, rng, rng_ctx, BACKEND_FN(P, enc));                      \
}                                                                              \
int mceliece_simd_##P##_dec(                                                   \
    uint8_t *ss, const uint8_t *ct, const uint8_t *sk) {                       \
    return run_dec(ss, ct, sk, BACKEND_FN(P, dec));                            \
}

DEFINE_PARAM_API(348864,   348864)
DEFINE_PARAM_API(348864f,  348864F)
DEFINE_PARAM_API(6688128,  6688128)
DEFINE_PARAM_API(6688128f, 6688128F)
