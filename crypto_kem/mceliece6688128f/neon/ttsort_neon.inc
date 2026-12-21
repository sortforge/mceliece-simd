/* ARM64 NEON backend for int32x4 and int64x2 (shared 128-bit template). */
#if defined(__aarch64__) || defined(_M_ARM64)
#include "ttsort_internal.h"
#include <arm_neon.h>

TTSORT_UNUSED static inline int32x4_t ttn32_tail_load(const int32_t *ptr, long long rem) {
    static const uint8_t ramp[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    static const int32_t off[4] = {0, 1, 2, 3};
    uint8_t sh_bytes = (uint8_t)(4u * (uint32_t)(4 - rem));
    uint8x16_t idx = vaddq_u8(vld1q_u8(ramp), vdupq_n_u8(sh_bytes));
    int32x4_t sh = vreinterpretq_s32_s8(
        vqtbl1q_s8(vreinterpretq_s8_s32(vld1q_s32(ptr + rem - 4)), idx));
    uint32x4_t mask = vcltq_s32(vld1q_s32(off), vdupq_n_s32((int32_t)rem));
    return vbslq_s32(mask, sh, vdupq_n_s32(INT32_MAX));
}

TTSORT_UNUSED static inline void ttn32_tail_store(int32_t *ptr, long long rem, int32x4_t v) {
    static const uint8_t ramp[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    static const int32_t off[4] = {0, 1, 2, 3};
    long long sh = 4 - rem;
    uint8x16_t idx = vsubq_u8(vld1q_u8(ramp), vdupq_n_u8((uint8_t)(4u * (uint32_t)sh)));
    int32x4_t vsh = vreinterpretq_s32_s8(vqtbl1q_s8(vreinterpretq_s8_s32(v), idx));
    int32x4_t keep = vld1q_s32(ptr + rem - 4);
    uint32x4_t mask = vcltq_s32(vld1q_s32(off), vdupq_n_s32((int32_t)sh));
    vst1q_s32(ptr + rem - 4, vbslq_s32(mask, keep, vsh));
}

TTSORT_UNUSED static inline int64x2_t ttn64_tail_load(const int64_t *ptr, long long rem) {
    (void)rem;
    return vextq_s64(vld1q_s64(ptr - 1), vdupq_n_s64(INT64_MAX), 1);
}

TTSORT_UNUSED static inline void ttn64_tail_store(int64_t *ptr, long long rem, int64x2_t v) {
    (void)rem;
    vst1q_s64(ptr - 1, vzip1q_s64(vld1q_s64(ptr - 1), v));
}

TTSORT_UNUSED static inline int32x4_t ttn32_load_tail(const int32_t *x, long long base, long long n) {
    static const uint8_t ramp[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    static const int32_t off[4] = {0, 1, 2, 3};
    long long pos = n < base + 4 ? n : base + 4;
    uint8_t sh_bytes = (uint8_t)(4u * ((4u - ((uint32_t)pos & 3u)) & 3u));
    int32x4_t raw = vld1q_s32(x + pos - 4);
    uint8x16_t idx = vaddq_u8(vld1q_u8(ramp), vdupq_n_u8(sh_bytes));
    int32x4_t sh = vreinterpretq_s32_s8(vqtbl1q_s8(vreinterpretq_s8_s32(raw), idx));
    uint32x4_t mask = vcltq_s32(vaddq_s32(vdupq_n_s32((int32_t)base), vld1q_s32(off)),
                                vdupq_n_s32((int32_t)pos));
    return vbslq_s32(mask, sh, vdupq_n_s32(INT32_MAX));
}

TTSORT_UNUSED static inline void ttn32_store_tail(int32_t *x, long long base, long long n, int32x4_t v) {
    static const uint8_t ramp[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    long long pos = n < base + 4 ? n : base + 4;
    uint8_t sh_bytes = (uint8_t)(4u * ((4u - ((uint32_t)pos & 3u)) & 3u));
    uint8x16_t idx = vsubq_u8(vld1q_u8(ramp), vdupq_n_u8(sh_bytes));
    int32x4_t sh = vreinterpretq_s32_s8(vqtbl1q_s8(vreinterpretq_s8_s32(v), idx));
    vst1q_s32(x + pos - 4, sh);
}

TTSORT_UNUSED static inline uint32x4_t ttn_u32_tail_load(const uint32_t *ptr, long long rem) {
    static const uint8_t ramp[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    static const int32_t off[4] = {0, 1, 2, 3};
    uint8_t sh_bytes = (uint8_t)(4u * (uint32_t)(4 - rem));
    uint8x16_t idx = vaddq_u8(vld1q_u8(ramp), vdupq_n_u8(sh_bytes));
    uint32x4_t sh = vreinterpretq_u32_u8(
        vqtbl1q_u8(vreinterpretq_u8_u32(vld1q_u32(ptr + rem - 4)), idx));
    uint32x4_t mask = vcltq_s32(vld1q_s32(off), vdupq_n_s32((int32_t)rem));
    return vbslq_u32(mask, sh, vdupq_n_u32(UINT32_MAX));
}

TTSORT_UNUSED static inline void ttn_u32_tail_store(uint32_t *ptr, long long rem, uint32x4_t v) {
    ttn32_tail_store((int32_t *)ptr, rem, vreinterpretq_s32_u32(v));
}

TTSORT_UNUSED static inline uint32x4_t ttn_u32_load_tail(const uint32_t *x, long long base, long long n) {
    static const uint8_t ramp[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    static const int32_t off[4] = {0, 1, 2, 3};
    long long pos = n < base + 4 ? n : base + 4;
    uint8_t sh_bytes = (uint8_t)(4u * ((4u - ((uint32_t)pos & 3u)) & 3u));
    uint32x4_t raw = vld1q_u32(x + pos - 4);
    uint8x16_t idx = vaddq_u8(vld1q_u8(ramp), vdupq_n_u8(sh_bytes));
    uint32x4_t sh = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(raw), idx));
    uint32x4_t mask = vcltq_s32(vaddq_s32(vdupq_n_s32((int32_t)base), vld1q_s32(off)),
                                vdupq_n_s32((int32_t)pos));
    return vbslq_u32(mask, sh, vdupq_n_u32(UINT32_MAX));
}

TTSORT_UNUSED static inline void ttn_u32_store_tail(uint32_t *x, long long base, long long n, uint32x4_t v) {
    ttn32_store_tail((int32_t *)x, base, n, vreinterpretq_s32_u32(v));
}

TTSORT_UNUSED static inline uint64x2_t ttn_u64_tail_load(const uint64_t *ptr, long long rem) {
    (void)rem;
    return vextq_u64(vld1q_u64(ptr - 1), vdupq_n_u64(UINT64_MAX), 1);
}

TTSORT_UNUSED static inline void ttn_u64_tail_store(uint64_t *ptr, long long rem, uint64x2_t v) {
    (void)rem;
    vst1q_u64(ptr - 1, vzip1q_u64(vld1q_u64(ptr - 1), v));
}

TTSORT_UNUSED static inline int32x4_t ttn32_rev4(int32x4_t v) {
    int32x4_t s = vrev64q_s32(v);
    return vextq_s32(s, s, 2);
}

TTSORT_UNUSED static inline uint32x4_t ttn_u32_rev4(uint32x4_t v) {
    uint32x4_t s = vrev64q_u32(v);
    return vextq_u32(s, s, 2);
}

TTSORT_UNUSED static inline int64x2_t ttn64_rev2(int64x2_t v) {
    return vextq_s64(v, v, 1);
}

TTSORT_UNUSED static inline uint64x2_t ttn_u64_rev2(uint64x2_t v) {
    return vextq_u64(v, v, 1);
}

TTSORT_UNUSED static inline int32x4_t ttn32_swap_halves(int32x4_t v) {
    return vextq_s32(v, v, 2);
}

TTSORT_UNUSED static inline uint32x4_t ttn_u32_swap_halves(uint32x4_t v) {
    return vextq_u32(v, v, 2);
}

TTSORT_UNUSED static inline int32x4_t ttn32_float_flip(int32x4_t v) {
    uint32x4_t m = vshrq_n_u32(vreinterpretq_u32_s32(vshrq_n_s32(v, 31)), 1);
    return vreinterpretq_s32_u32(veorq_u32(vreinterpretq_u32_s32(v), m));
}

TTSORT_UNUSED static inline int64x2_t ttn64_float_flip(int64x2_t v) {
    uint64x2_t m = vshrq_n_u64(vreinterpretq_u64_s64(vshrq_n_s64(v, 63)), 1);
    return vreinterpretq_s64_u64(veorq_u64(vreinterpretq_u64_s64(v), m));
}

#define V128_B            neon
#define V128_PFX32        ttn32
#define V128_PFX32U       ttn32_u
#define V128_PFX32F       ttn32f
#define V128_PFX64        ttn64
#define V128_PFX64U       ttn64_u
#define V128_PFX64F       ttn64f
#define V128_VEC32        int32x4_t
#define V128_VEC32U       uint32x4_t
#define V128_VEC64        int64x2_t
#define V128_VEC64U       uint64x2_t
#define V128_REGS_32      1
#define V128_NATIVE_U64   1
#define V128_AUX_BACKEND  4

#define V128_STORE4_32(p, a, b, c, d) do { \
    int32x4x4_t v4_ = { { (a), (b), (c), (d) } }; \
    vst4q_s32((int32_t *)(p), v4_); \
} while (0)
#define V128_STORE4_32U(p, a, b, c, d) do { \
    uint32x4x4_t v4_ = { { (a), (b), (c), (d) } }; \
    vst4q_u32((uint32_t *)(p), v4_); \
} while (0)
#define V128_STORE2_64(p, a, b) do { \
    int64x2x2_t v2_ = { { (a), (b) } }; \
    vst2q_s64((int64_t *)(p), v2_); \
} while (0)
#define V128_STORE2_64U(p, a, b) do { \
    uint64x2x2_t v2_ = { { (a), (b) } }; \
    vst2q_u64((uint64_t *)(p), v2_); \
} while (0)

#define V128_LOAD32(p)      vld1q_s32((const int32_t *)(p))
#define V128_STORE32(p, v)  vst1q_s32((int32_t *)(p), (v))
#define V128_LOAD32U(p)     vld1q_u32((const uint32_t *)(p))
#define V128_STORE32U(p, v) vst1q_u32((uint32_t *)(p), (v))
#define V128_LOAD64(p)      vld1q_s64((const int64_t *)(p))
#define V128_STORE64(p, v)  vst1q_s64((int64_t *)(p), (v))
#define V128_LOAD64U(p)     vld1q_u64((const uint64_t *)(p))
#define V128_STORE64U(p, v) vst1q_u64((uint64_t *)(p), (v))
#define V128_SET1_32(x)     vdupq_n_s32(x)
#define V128_SET1_32U(x)    vdupq_n_u32(x)
#define V128_SET1_64(x)     vdupq_n_s64(x)
#define V128_SET1_64U(x)    vdupq_n_u64(x)
#define V128_XOR32(a, b)    veorq_s32((a), (b))
#define V128_XOR32U(a, b)   veorq_u32((a), (b))
#define V128_XOR64(a, b)    veorq_s64((a), (b))
#define V128_XOR64U(a, b)   veorq_u64((a), (b))
#define V128_NOT32(v)       vmvnq_s32(v)
#define V128_NOT32U(v)      vmvnq_u32(v)

#define V128_MM32(a, b) do { \
    int32x4_t tt_lo = vminq_s32((a), (b)); \
    (b) = vmaxq_s32((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define V128_MM32U(a, b) do { \
    uint32x4_t tt_lo = vminq_u32((a), (b)); \
    (b) = vmaxq_u32((a), (b)); \
    (a) = tt_lo; \
} while (0)

#define V128_MIN32(a, b) do { \
    (a) = vminq_s32((a), (b)); \
} while (0)

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define V128_MM64(a, b) do { \
    int64x2_t tt_m_, tt_t_; \
    __asm__("cmgt %2.2d, %0.2d, %1.2d\n\t" \
            "mov  %3.16b, %0.16b\n\t" \
            "bit  %0.16b, %1.16b, %2.16b\n\t" \
            "bit  %1.16b, %3.16b, %2.16b" \
            : "+w"(a), "+w"(b), "=&w"(tt_m_), "=&w"(tt_t_)); \
} while (0)

#define V128_MM64U(a, b) do { \
    uint64x2_t tt_m_, tt_t_; \
    __asm__("cmhi %2.2d, %0.2d, %1.2d\n\t" \
            "mov  %3.16b, %0.16b\n\t" \
            "bit  %0.16b, %1.16b, %2.16b\n\t" \
            "bit  %1.16b, %3.16b, %2.16b" \
            : "+w"(a), "+w"(b), "=&w"(tt_m_), "=&w"(tt_t_)); \
} while (0)
#else
#define V128_MM64(a, b) do { \
    uint64x2_t tt_m = vcgtq_s64((a), (b)); \
    int64x2_t tt_a = (a); \
    (a) = vbslq_s64(tt_m, (b), (a)); \
    (b) = vbslq_s64(tt_m, tt_a, (b)); \
} while (0)

#define V128_MM64U(a, b) do { \
    uint64x2_t tt_m = vcgtq_u64((a), (b)); \
    uint64x2_t tt_a = (a); \
    (a) = vbslq_u64(tt_m, (b), (a)); \
    (b) = vbslq_u64(tt_m, tt_a, (b)); \
} while (0)
#endif

#define V128_MIN64(a, b) do { \
    (a) = vbslq_s64(vcgtq_s64((a), (b)), (b), (a)); \
} while (0)

#define V128_REV4_32(v)        ttn32_rev4(v)
#define V128_REV4_32U(v)       ttn_u32_rev4(v)
#define V128_REV2_64(v)        ttn64_rev2(v)
#define V128_REV2_64U(v)       ttn_u64_rev2(v)
#define V128_SWAP_PAIRS32(v)   vrev64q_s32(v)
#define V128_SWAP_PAIRS32U(v)  vrev64q_u32(v)
#define V128_SWAP_HALVES32(v)  ttn32_swap_halves(v)
#define V128_SWAP_HALVES32U(v) ttn_u32_swap_halves(v)
#define V128_R1_32(vk, vm) do { \
    int32x4_t r1_lo = *(vk), r1_hi = vrev64q_s32(*(vm)); \
    V128_MM32(r1_lo, r1_hi); \
    int32x4_t r1_hs = vrev64q_s32(r1_hi); \
    *(vk) = vtrn1q_s32(r1_lo, r1_hs); \
    *(vm) = vtrn2q_s32(r1_lo, r1_hs); \
} while (0)
#define V128_R2_32(vk, vm) do { \
    int32x4_t r2_lo = *(vk), r2_hi = ttn32_rev4(*(vm)); \
    V128_MM32(r2_lo, r2_hi); \
    int32x4_t r2_nk = vcombine_s32(vget_low_s32(r2_lo), vget_high_s32(r2_hi)); \
    int32x4_t r2_nm = vrev64q_s32(vextq_s32(r2_lo, r2_hi, 2)); \
    int32x4_t r2_pk = vrev64q_s32(r2_nk), r2_pm = vrev64q_s32(r2_nm); \
    *(vk) = vtrn1q_s32(vminq_s32(r2_nk, r2_pk), vmaxq_s32(r2_nk, r2_pk)); \
    *(vm) = vtrn1q_s32(vminq_s32(r2_nm, r2_pm), vmaxq_s32(r2_nm, r2_pm)); \
} while (0)
#define V128_R1_32U(vk, vm) do { \
    uint32x4_t r1_lo = *(vk), r1_hi = vrev64q_u32(*(vm)); \
    V128_MM32U(r1_lo, r1_hi); \
    uint32x4_t r1_hs = vrev64q_u32(r1_hi); \
    *(vk) = vtrn1q_u32(r1_lo, r1_hs); \
    *(vm) = vtrn2q_u32(r1_lo, r1_hs); \
} while (0)
#define V128_R2_32U(vk, vm) do { \
    uint32x4_t r2_lo = *(vk), r2_hi = ttn_u32_rev4(*(vm)); \
    V128_MM32U(r2_lo, r2_hi); \
    uint32x4_t r2_nk = vcombine_u32(vget_low_u32(r2_lo), vget_high_u32(r2_hi)); \
    uint32x4_t r2_nm = vrev64q_u32(vextq_u32(r2_lo, r2_hi, 2)); \
    uint32x4_t r2_pk = vrev64q_u32(r2_nk), r2_pm = vrev64q_u32(r2_nm); \
    *(vk) = vtrn1q_u32(vminq_u32(r2_nk, r2_pk), vmaxq_u32(r2_nk, r2_pk)); \
    *(vm) = vtrn1q_u32(vminq_u32(r2_nm, r2_pm), vmaxq_u32(r2_nm, r2_pm)); \
} while (0)
#define V128_R1_64(vk, vm) do { \
    int64x2_t r1_lo = *(vk), r1_hi = vextq_s64(*(vm), *(vm), 1); \
    V128_MM64(r1_lo, r1_hi); \
    *(vk) = vcombine_s64(vget_low_s64(r1_lo), vget_high_s64(r1_hi)); \
    *(vm) = vextq_s64(r1_lo, r1_hi, 1); \
} while (0)
#define V128_R1_64U(vk, vm) do { \
    uint64x2_t r1_lo = *(vk), r1_hi = vextq_u64(*(vm), *(vm), 1); \
    V128_MM64U(r1_lo, r1_hi); \
    *(vk) = vcombine_u64(vget_low_u64(r1_lo), vget_high_u64(r1_hi)); \
    *(vm) = vextq_u64(r1_lo, r1_hi, 1); \
} while (0)
#define V128_TRN1_32(a, b)     vtrn1q_s32((a), (b))
#define V128_TRN2_32(a, b)     vtrn2q_s32((a), (b))
#define V128_TRN1_32U(a, b)    vtrn1q_u32((a), (b))
#define V128_TRN2_32U(a, b)    vtrn2q_u32((a), (b))
#define V128_ZIP1_32(a, b)     vzip1q_s32((a), (b))
#define V128_ZIP2_32(a, b)     vzip2q_s32((a), (b))
#define V128_ZIP1_32U(a, b)    vzip1q_u32((a), (b))
#define V128_ZIP2_32U(a, b)    vzip2q_u32((a), (b))
#define V128_ZIP1_64(a, b)     vtrn1q_s64((a), (b))
#define V128_ZIP2_64(a, b)     vtrn2q_s64((a), (b))
#define V128_ZIP1_64U(a, b)    vtrn1q_u64((a), (b))
#define V128_ZIP2_64U(a, b)    vtrn2q_u64((a), (b))
#define V128_ZIP1_64_32(a, b) \
    vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b)))
#define V128_ZIP2_64_32(a, b) \
    vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b)))
#define V128_ZIP1_64_32U(a, b) \
    vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(a), vreinterpretq_u64_u32(b)))
#define V128_ZIP2_64_32U(a, b) \
    vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(a), vreinterpretq_u64_u32(b)))
#define V128_EXT32(a, b, imm)         vextq_s32((a), (b), (imm))
#define V128_EXT32U(a, b, imm)        vextq_u32((a), (b), (imm))
#define V128_GET_LANE32(v, imm)       vgetq_lane_s32((v), (imm))
#define V128_GET_LANE32U(v, imm)      vgetq_lane_u32((v), (imm))
#define V128_SET_LANE32(val, v, imm)  vsetq_lane_s32((val), (v), (imm))
#define V128_SET_LANE32U(val, v, imm) vsetq_lane_u32((val), (v), (imm))

#define V128_TAIL_LOAD32(p, rem)         ttn32_tail_load((p), (rem))
#define V128_TAIL_STORE32(p, rem, v)     ttn32_tail_store((p), (rem), (v))
#define V128_TAIL_LOAD32U(p, rem)        ttn_u32_tail_load((p), (rem))
#define V128_TAIL_STORE32U(p, rem, v)    ttn_u32_tail_store((p), (rem), (v))
#define V128_TAIL_LOAD64(p, rem)         ttn64_tail_load((p), (rem))
#define V128_TAIL_STORE64(p, rem, v)     ttn64_tail_store((p), (rem), (v))
#define V128_TAIL_LOAD64U(p, rem)        ttn_u64_tail_load((p), (rem))
#define V128_TAIL_STORE64U(p, rem, v)    ttn_u64_tail_store((p), (rem), (v))
#define V128_LOAD_TAIL32(x, base, n)     ttn32_load_tail((x), (base), (n))
#define V128_STORE_TAIL32(x, base, n, v) ttn32_store_tail((x), (base), (n), (v))
#define V128_LOAD_TAIL32U(x, base, n)    ttn_u32_load_tail((x), (base), (n))
#define V128_STORE_TAIL32U(x, base, n, v) ttn_u32_store_tail((x), (base), (n), (v))

#define V128_FLOAT_FLIP32(v) ttn32_float_flip(v)
#define V128_FLOAT_FLIP64(v) ttn64_float_flip(v)

#include "ttsort_vec128.inc"
#endif /* __aarch64__ || _M_ARM64 */
