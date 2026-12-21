/*
 * Clean-slate baseline ARMv8-A NEON 128-bit vector primitives for Classic McEliece.
 * Requires only baseline AArch64 ASIMD (no SVE or SHA3 extensions).
 */
#ifndef VEC128_H
#define VEC128_H

#if !defined(__aarch64__) && !defined(_M_ARM64)
#error "Classic McEliece NEON implementation requires AArch64 (baseline ARMv8-A NEON)"
#endif

#include <arm_neon.h>
#include <stdint.h>
#include "crypto_uint32.h"

typedef uint64x2_t vec128;

#define VEC128_INIT(a0, a1) { (uint64_t)(a0), (uint64_t)(a1) }

static inline vec128 vec128_setzero(void)
{
    return vdupq_n_u64(0);
}

static inline vec128 vec128_set1_16b(uint16_t a)
{
    return vreinterpretq_u64_u16(vdupq_n_u16(a));
}

static inline vec128 vec128_set1_32b(uint32_t a)
{
    return vreinterpretq_u64_u32(vdupq_n_u32(a));
}

static inline vec128 vec128_set2x(uint64_t a0, uint64_t a1)
{
    return vsetq_lane_u64(a1, vdupq_n_u64(a0), 1);
}

static inline vec128 vec128_setbits(uint64_t a)
{
    return vdupq_n_u64(-a);
}

#define vec128_extract(a, i) ((uint64_t)vgetq_lane_u64((a), (i)))

static inline int vec128_testz(vec128 a)
{
    uint32_t m = vmaxvq_u32(vreinterpretq_u32_u64(a));
    return (int)crypto_uint32_zero_01(m);
}

static inline vec128 vec128_and(vec128 a, vec128 b)
{
    return vandq_u64(a, b);
}

static inline vec128 vec128_xor(vec128 a, vec128 b)
{
    return veorq_u64(a, b);
}

static inline vec128 vec128_or(vec128 a, vec128 b)
{
    return vorrq_u64(a, b);
}

static inline vec128 vec128_bic(vec128 a, vec128 b)
{
    return vbicq_u64(a, b);
}

static inline vec128 vec128_bsl(vec128 m, vec128 t, vec128 f)
{
    return vbslq_u64(m, t, f);
}

/* Constant-time 128-bit conditional swap using NEON bitwise select (bsl/bit). */
static inline void vec128_cswap(vec128 *a, vec128 *b, vec128 m)
{
    vec128 va = *a;
    vec128 vb = *b;
    *a = vbslq_u64(m, vb, va);
    *b = vbslq_u64(m, va, vb);
}

#define vec128_sll_2x(a, s) vshlq_n_u64((a), (s))
#define vec128_srl_2x(a, s) vshrq_n_u64((a), (s))

static inline vec128 vec128_unpack_low(vec128 a, vec128 b)
{
    return vtrn1q_u64(a, b);
}

static inline vec128 vec128_unpack_high(vec128 a, vec128 b)
{
    return vtrn2q_u64(a, b);
}

static inline vec128 vec128_load_unaligned(const unsigned char *in)
{
    return vreinterpretq_u64_u8(vld1q_u8(in));
}

static inline void vec128_store_unaligned(unsigned char *out, vec128 in)
{
    vst1q_u8(out, vreinterpretq_u8_u64(in));
}

#endif
