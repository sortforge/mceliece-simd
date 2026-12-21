/*
 * mceliece-simd (v0.1.0)
 * Constant-time SIMD Classic McEliece KEM (AVX-512 & ARM64 NEON).
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */
#ifndef MCELIECE_SIMD_H
#define MCELIECE_SIMD_H

#include <stddef.h>
#include <stdint.h>

#define MCELIECE_SIMD_VERSION_MAJOR 0
#define MCELIECE_SIMD_VERSION_MINOR 1
#define MCELIECE_SIMD_VERSION_PATCH 0

#ifndef MCELIECE_SIMD_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(MCELIECE_SIMD_BUILDING)
#      define MCELIECE_SIMD_API __declspec(dllexport)
#    elif defined(MCELIECE_SIMD_SHARED)
#      define MCELIECE_SIMD_API __declspec(dllimport)
#    else
#      define MCELIECE_SIMD_API
#    endif
#  elif defined(__GNUC__) && __GNUC__ >= 4
#    define MCELIECE_SIMD_API __attribute__((visibility("default")))
#  else
#    define MCELIECE_SIMD_API
#  endif
#endif

/* Status codes */
#define MCELIECE_SIMD_OK               0
#define MCELIECE_SIMD_ERR_UNSUPPORTED (-1)
#define MCELIECE_SIMD_ERR_NULL_PTR    (-2)
#define MCELIECE_SIMD_ERR_RNG         (-3)

/* Parameter set sizes (bytes) — Classic McEliece Round 4 / ISO/IEC 18033-2 */
#define MCELIECE_SIMD_348864_PUBLICKEYBYTES   261120u
#define MCELIECE_SIMD_348864_SECRETKEYBYTES     6492u
#define MCELIECE_SIMD_348864_CIPHERTEXTBYTES      96u
#define MCELIECE_SIMD_348864_BYTES                32u

#define MCELIECE_SIMD_348864F_PUBLICKEYBYTES  261120u
#define MCELIECE_SIMD_348864F_SECRETKEYBYTES    6492u
#define MCELIECE_SIMD_348864F_CIPHERTEXTBYTES     96u
#define MCELIECE_SIMD_348864F_BYTES               32u

#define MCELIECE_SIMD_6688128_PUBLICKEYBYTES 1044992u
#define MCELIECE_SIMD_6688128_SECRETKEYBYTES   13932u
#define MCELIECE_SIMD_6688128_CIPHERTEXTBYTES    208u
#define MCELIECE_SIMD_6688128_BYTES               32u

#define MCELIECE_SIMD_6688128F_PUBLICKEYBYTES 1044992u
#define MCELIECE_SIMD_6688128F_SECRETKEYBYTES   13932u
#define MCELIECE_SIMD_6688128F_CIPHERTEXTBYTES    208u
#define MCELIECE_SIMD_6688128F_BYTES               32u

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Caller-supplied cryptographically secure RNG callback.
 * Must write `len` random bytes to `out` and return 0 on success (non-zero on error).
 */
typedef int (*mceliece_simd_rng_fn)(uint8_t *out, size_t len, void *ctx);

/* Runtime backend detection ("avx512", "neon", or "none"). */
MCELIECE_SIMD_API const char *mceliece_simd_backend_name(void);

/* Returns 1 if a SIMD backend is compiled and supported by the current CPU, else 0. */
MCELIECE_SIMD_API int mceliece_simd_is_supported(void);

/* Securely zeroes a memory buffer without being optimized away. */
MCELIECE_SIMD_API void mceliece_simd_zeroize(void *buf, size_t len);

/* ---- mceliece348864 ---- */
MCELIECE_SIMD_API int mceliece_simd_348864_keypair(
    uint8_t *pk, uint8_t *sk, mceliece_simd_rng_fn rng, void *rng_ctx);
MCELIECE_SIMD_API int mceliece_simd_348864_enc(
    uint8_t *ct, uint8_t *ss, const uint8_t *pk, mceliece_simd_rng_fn rng, void *rng_ctx);
MCELIECE_SIMD_API int mceliece_simd_348864_dec(
    uint8_t *ss, const uint8_t *ct, const uint8_t *sk);

/* ---- mceliece348864f ---- */
MCELIECE_SIMD_API int mceliece_simd_348864f_keypair(
    uint8_t *pk, uint8_t *sk, mceliece_simd_rng_fn rng, void *rng_ctx);
MCELIECE_SIMD_API int mceliece_simd_348864f_enc(
    uint8_t *ct, uint8_t *ss, const uint8_t *pk, mceliece_simd_rng_fn rng, void *rng_ctx);
MCELIECE_SIMD_API int mceliece_simd_348864f_dec(
    uint8_t *ss, const uint8_t *ct, const uint8_t *sk);

/* ---- mceliece6688128 ---- */
MCELIECE_SIMD_API int mceliece_simd_6688128_keypair(
    uint8_t *pk, uint8_t *sk, mceliece_simd_rng_fn rng, void *rng_ctx);
MCELIECE_SIMD_API int mceliece_simd_6688128_enc(
    uint8_t *ct, uint8_t *ss, const uint8_t *pk, mceliece_simd_rng_fn rng, void *rng_ctx);
MCELIECE_SIMD_API int mceliece_simd_6688128_dec(
    uint8_t *ss, const uint8_t *ct, const uint8_t *sk);

/* ---- mceliece6688128f ---- */
MCELIECE_SIMD_API int mceliece_simd_6688128f_keypair(
    uint8_t *pk, uint8_t *sk, mceliece_simd_rng_fn rng, void *rng_ctx);
MCELIECE_SIMD_API int mceliece_simd_6688128f_enc(
    uint8_t *ct, uint8_t *ss, const uint8_t *pk, mceliece_simd_rng_fn rng, void *rng_ctx);
MCELIECE_SIMD_API int mceliece_simd_6688128f_dec(
    uint8_t *ss, const uint8_t *ct, const uint8_t *sk);

#ifdef __cplusplus
}
#endif

#endif /* MCELIECE_SIMD_H */
