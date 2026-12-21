/*
 * Shared 128-bit SIMD backend template (int32x4, uint32x4, int64x2, uint64x2)
 * for SSE4.2, NEON, and WASM SIMD128.
 *
 * Delegates the 32-bit and 64-bit engines to ttsort_vec128_32.inc and
 * ttsort_vec128_64.inc so signed and native-unsigned (or fused-XOR) paths
 * share identical kernels and respect TTSORT_SUPERCOP_*_ONLY build guards.
 */

#ifndef V128_VEC32
#define V128_VEC32 V128_VEC
#endif
#ifndef V128_VEC64
#define V128_VEC64 V128_VEC
#endif
#ifndef V128_XOR32
#define V128_XOR32 V128_XOR
#endif
#ifndef V128_XOR64
#define V128_XOR64 V128_XOR
#endif
#ifndef V128_ZIP1_64_32
#define V128_ZIP1_64_32 V128_ZIP1_64
#endif
#ifndef V128_ZIP2_64_32
#define V128_ZIP2_64_32 V128_ZIP2_64
#endif
#ifndef V128_NOT32
#define V128_NOT32(v) V128_XOR32((v), V128_SET1_32(-1))
#endif
#ifndef V128_AUX_BACKEND
#define V128_AUX_BACKEND 1
#endif

/* Defaults for unsigned 32-bit vector macros on untyped-vector ISAs (__m128i, v128_t). */
#ifndef V128_VEC32U
#define V128_VEC32U V128_VEC32
#endif
#ifndef V128_LOAD32U
#define V128_LOAD32U V128_LOAD32
#endif
#ifndef V128_STORE32U
#define V128_STORE32U V128_STORE32
#endif
#ifndef V128_SET1_32U
#define V128_SET1_32U V128_SET1_32
#endif
#ifndef V128_XOR32U
#define V128_XOR32U V128_XOR32
#endif
#ifndef V128_NOT32U
#define V128_NOT32U V128_NOT32
#endif
#ifndef V128_REV4_32U
#define V128_REV4_32U V128_REV4_32
#endif
#ifndef V128_SWAP_PAIRS32U
#define V128_SWAP_PAIRS32U V128_SWAP_PAIRS32
#endif
#ifndef V128_SWAP_HALVES32U
#define V128_SWAP_HALVES32U V128_SWAP_HALVES32
#endif
#ifndef V128_TRN1_32U
#define V128_TRN1_32U V128_TRN1_32
#endif
#ifndef V128_TRN2_32U
#define V128_TRN2_32U V128_TRN2_32
#endif
#ifndef V128_ZIP1_32U
#define V128_ZIP1_32U V128_ZIP1_32
#endif
#ifndef V128_ZIP2_32U
#define V128_ZIP2_32U V128_ZIP2_32
#endif
#ifndef V128_ZIP1_64_32U
#define V128_ZIP1_64_32U V128_ZIP1_64_32
#endif
#ifndef V128_ZIP2_64_32U
#define V128_ZIP2_64_32U V128_ZIP2_64_32
#endif
#if defined(V128_EXT32) && !defined(V128_EXT32U)
#define V128_EXT32U V128_EXT32
#endif
#if defined(V128_GET_LANE32) && !defined(V128_GET_LANE32U)
#define V128_GET_LANE32U V128_GET_LANE32
#endif
#if defined(V128_SET_LANE32) && !defined(V128_SET_LANE32U)
#define V128_SET_LANE32U V128_SET_LANE32
#endif

#define V128_CAT2(a, b) a##_##b
#define V128_CAT(a, b)  V128_CAT2(a, b)
#define V128_FN32(name) V128_CAT(V128_PFX32, name)
#define V128_FN64(name) V128_CAT(V128_PFX64, name)
#define V128_PUB(name)  V128_CAT(ttsort, V128_CAT(V128_B, name))
#if defined(__GNUC__) || defined(__clang__)
#define V128_AINLINE    static inline __attribute__((always_inline))
#else
#define V128_AINLINE    static inline
#endif

#if !defined(TTSORT_SUPERCOP_UINT32_ONLY) && !defined(TTSORT_SUPERCOP_INT64_ONLY) && !defined(TTSORT_SUPERCOP_UINT64_ONLY)
/* ==================== Signed int32x4 engine ==================== */
#define V32_PFX         V128_PFX32
#define V32_B           V128_B
#define V32_TY          int32_t
#define V32_VEC         V128_VEC32
#define V32_LOAD        V128_LOAD32
#define V32_STORE       V128_STORE32
#define V32_SET1        V128_SET1_32
#define V32_XOR         V128_XOR32
#define V32_NOT         V128_NOT32
#define V32_MM          V128_MM32
#define V32_INF         INT32_MAX
#define V32_SCALAR_MM   ttsort_ct_minmax32
#define V32_SORT_SMALL  ttsort_sort_small32
#define V32_REV4        V128_REV4_32
#define V32_SWAP_PAIRS  V128_SWAP_PAIRS32
#define V32_SWAP_HALVES V128_SWAP_HALVES32
#define V32_TRN1        V128_TRN1_32
#define V32_TRN2        V128_TRN2_32
#define V32_ZIP1        V128_ZIP1_32
#define V32_ZIP2        V128_ZIP2_32
#define V32_ZIP1_64     V128_ZIP1_64_32
#define V32_ZIP2_64     V128_ZIP2_64_32
#define V32_TAIL_LOAD   V128_TAIL_LOAD32
#define V32_TAIL_STORE  V128_TAIL_STORE32
#define V32_LOAD_TAIL   V128_LOAD_TAIL32
#define V32_STORE_TAIL  V128_STORE_TAIL32
#ifdef V128_SPLIT_EO32
#define V32_SPLIT_EO    V128_SPLIT_EO32
#endif
#ifdef V128_R1_32
#define V32_R1          V128_R1_32
#endif
#ifdef V128_R2_32
#define V32_R2          V128_R2_32
#endif
#ifdef V128_STORE4_32
#define V32_STORE4      V128_STORE4_32
#endif
#ifdef V128_REGS_32
#define V32_REGS_32     1
#define V32_EXT         V128_EXT32
#define V32_GET_LANE    V128_GET_LANE32
#define V32_SET_LANE    V128_SET_LANE32
#endif
#ifndef TTSORT_SUPERCOP_ONLY
#define V32_FLOAT_FLIP  V128_FLOAT_FLIP32
#endif
#include "ttsort_vec128_32.inc"
#endif /* int32 */

#if !defined(TTSORT_SUPERCOP_INT32_ONLY) && !defined(TTSORT_SUPERCOP_INT64_ONLY) && !defined(TTSORT_SUPERCOP_UINT64_ONLY)
/* ==================== Native unsigned uint32x4 engine ==================== */
#define V32_PFX         V128_PFX32U
#define V32_B           V128_B
#define V32_TY          uint32_t
#define V32_VEC         V128_VEC32U
#define V32_LOAD        V128_LOAD32U
#define V32_STORE       V128_STORE32U
#define V32_SET1        V128_SET1_32U
#define V32_XOR         V128_XOR32U
#define V32_NOT         V128_NOT32U
#define V32_MM          V128_MM32U
#define V32_INF         UINT32_MAX
#define V32_SCALAR_MM   ttsort_ct_minmax_u32
#define V32_SORT_SMALL  ttsort_sort_small_u32
#define V32_REV4        V128_REV4_32U
#define V32_SWAP_PAIRS  V128_SWAP_PAIRS32U
#define V32_SWAP_HALVES V128_SWAP_HALVES32U
#define V32_TRN1        V128_TRN1_32U
#define V32_TRN2        V128_TRN2_32U
#define V32_ZIP1        V128_ZIP1_32U
#define V32_ZIP2        V128_ZIP2_32U
#define V32_ZIP1_64     V128_ZIP1_64_32U
#define V32_ZIP2_64     V128_ZIP2_64_32U
#define V32_TAIL_LOAD   V128_TAIL_LOAD32U
#define V32_TAIL_STORE  V128_TAIL_STORE32U
#define V32_LOAD_TAIL   V128_LOAD_TAIL32U
#define V32_STORE_TAIL  V128_STORE_TAIL32U
#ifdef V128_SPLIT_EO32
#define V32_SPLIT_EO    V128_SPLIT_EO32
#endif
#ifdef V128_R1_32U
#define V32_R1          V128_R1_32U
#endif
#ifdef V128_R2_32U
#define V32_R2          V128_R2_32U
#endif
#ifdef V128_STORE4_32U
#define V32_STORE4      V128_STORE4_32U
#endif
#ifdef V128_REGS_32
#define V32_REGS_32     1
#define V32_EXT         V128_EXT32U
#define V32_GET_LANE    V128_GET_LANE32U
#define V32_SET_LANE    V128_SET_LANE32U
#endif
#define V32_NATIVE_UINT 1
#include "ttsort_vec128_32.inc"
#endif /* uint32 */

#if !defined(TTSORT_SUPERCOP_INT32_ONLY) && !defined(TTSORT_SUPERCOP_UINT32_ONLY)
#if !(defined(V128_NATIVE_U64) && defined(TTSORT_SUPERCOP_UINT64_ONLY))
/* ==================== Signed int64x2 (+ fused-XOR uint64x2 when !NATIVE_U64) ==================== */
#define V64_PFX         V128_PFX64
#define V64_B           V128_B
#define V64_TY          int64_t
#define V64_VEC         V128_VEC64
#define V64_LOAD        V128_LOAD64
#define V64_STORE       V128_STORE64
#define V64_SET1        V128_SET1_64
#define V64_XOR         V128_XOR64
#define V64_MM          V128_MM64
#define V64_INF         INT64_MAX
#define V64_SCALAR_MM   ttsort_ct_minmax64
#define V64_SORT_SMALL  ttsort_sort_small64
#define V64_REV2        V128_REV2_64
#define V64_ZIP1        V128_ZIP1_64
#define V64_ZIP2        V128_ZIP2_64
#define V64_TAIL_LOAD   V128_TAIL_LOAD64
#define V64_TAIL_STORE  V128_TAIL_STORE64
#ifdef V128_R1_64
#define V64_R1          V128_R1_64
#endif
#ifdef V128_STORE2_64
#define V64_STORE2      V128_STORE2_64
#endif
#if defined(V128_REGS_32) && defined(V128_NATIVE_U64)
#define V64_REGS_32     1
#endif
#ifndef V128_NATIVE_U64
#ifndef TTSORT_SUPERCOP_INT64_ONLY
#define V64_EMIT_FUSED_U64 1
#define V64_TAIL_LOAD_XOR  V128_TAIL_LOAD64_XOR
#endif
#ifdef TTSORT_SUPERCOP_UINT64_ONLY
#define V64_SKIP_SIGNED_PUB 1
#endif
#endif
#ifndef TTSORT_SUPERCOP_ONLY
#define V64_FLOAT_FLIP  V128_FLOAT_FLIP64
#endif
#include "ttsort_vec128_64.inc"
#endif /* int64 / fused uint64 */

#if defined(V128_NATIVE_U64) && !defined(TTSORT_SUPERCOP_INT64_ONLY)
/* ==================== Native unsigned uint64x2 engine (NEON) ==================== */
#define V64_PFX         V128_PFX64U
#define V64_B           V128_B
#define V64_TY          uint64_t
#define V64_VEC         V128_VEC64U
#define V64_LOAD        V128_LOAD64U
#define V64_STORE       V128_STORE64U
#define V64_SET1        V128_SET1_64U
#define V64_XOR         V128_XOR64U
#define V64_MM          V128_MM64U
#define V64_INF         UINT64_MAX
#define V64_SCALAR_MM   ttsort_ct_minmax_u64
#define V64_SORT_SMALL  ttsort_sort_small_u64
#define V64_REV2        V128_REV2_64U
#define V64_ZIP1        V128_ZIP1_64U
#define V64_ZIP2        V128_ZIP2_64U
#define V64_TAIL_LOAD   V128_TAIL_LOAD64U
#define V64_TAIL_STORE  V128_TAIL_STORE64U
#ifdef V128_R1_64U
#define V64_R1          V128_R1_64U
#endif
#ifdef V128_STORE2_64U
#define V64_STORE2      V128_STORE2_64U
#endif
#if defined(V128_REGS_32) && defined(V128_NATIVE_U64)
#define V64_REGS_32     1
#endif
#define V64_NATIVE_UINT 1
#include "ttsort_vec128_64.inc"
#endif /* native uint64 */
#endif /* 64-bit */

#ifndef TTSORT_SUPERCOP_ONLY

/* ==================== Vertical streaming top-k ==================== */

static inline void V128_FN32(sort_pow2_asc_tk)(int32_t *p, long long n)  { V128_FN32(sort_pow2)(p, n, 0); }
static inline void V128_FN32(sort_pow2_desc_tk)(int32_t *p, long long n) { V128_FN32(sort_pow2)(p, n, 1); }
static inline void V128_FN32(merge_pow2_asc_tk)(int32_t *p, long long n) { V128_FN32(V_pow2)(p, n, 0); }

#define TOPK_PFX            V128_PFX32
#define TOPK_TY             int32_t
#define TOPK_UTY            uint32_t
#define TOPK_FLOAT_TY       float
#define TOPK_FLOAT_FLIP     V128_FLOAT_FLIP32
#define TOPK_SCALAR_FLIP    ttsort_flip_f32_u32
#define TOPK_VEC            V128_VEC32
#define TOPK_LANES          4
#define TOPK_MAX            INT32_MAX
#define TOPK_LOAD           V128_LOAD32
#define TOPK_STORE          V128_STORE32
#define TOPK_SET1           V128_SET1_32
#define TOPK_XOR            V128_XOR32
#define TOPK_MM             V128_MM32
#define TOPK_VMIN           V128_MIN32
#define TOPK_SCALAR_MM      ttsort_ct_minmax32
#define TOPK_SORT_FULL      V128_PUB(int32)
#define TOPK_SORT_POW2_ASC  V128_FN32(sort_pow2_asc_tk)
#define TOPK_SORT_POW2_DESC V128_FN32(sort_pow2_desc_tk)
#define TOPK_MERGE_POW2_ASC V128_FN32(merge_pow2_asc_tk)
#define TOPK_MERGE_MIN(acc, blk, B) \
    for (long long tt_i = 0; tt_i < (B); tt_i += 4) { \
        V128_VEC32 tt_a = V128_LOAD32((acc) + tt_i), tt_b = V128_LOAD32((blk) + tt_i); \
        V128_MIN32(tt_a, tt_b); \
        V128_STORE32((acc) + tt_i, tt_a); \
    }
#if TTSORT_MAX_STACK_BYTES >= 8192
#define TOPK_STACK_MAX_B    512
#elif TTSORT_MAX_STACK_BYTES >= 4096
#define TOPK_STACK_MAX_B    256
#else
#define TOPK_STACK_MAX_B    64
#endif
#define TOPK_PUB_SMALL      V128_PUB(int32_topk)
#define TOPK_PUB_LARGE      V128_PUB(int32_topk_largest)
#define TOPK_PUB_U_SMALL    V128_PUB(uint32_topk)
#define TOPK_PUB_U_LARGE    V128_PUB(uint32_topk_largest)
#define TOPK_PUB_F_SMALL    V128_PUB(float32_topk)
#define TOPK_PUB_F_LARGE    V128_PUB(float32_topk_largest)
#define TOPK_MASK_ZERO      0u
#define TOPK_MASK_ONES      0xFFFFFFFFu
#define TOPK_MASK_SIGN      0x80000000u
#define TOPK_MASK_SIGN_INV  0x7FFFFFFFu
#ifdef V128_REGS_32
#define TOPK_REGS_32
#endif
#include "ttsort_topk_vec.inc"

static inline void V128_FN64(sort_pow2_asc_tk)(int64_t *p, long long n)  { V128_FN64(sort_pow2)(p, n, 0); }
static inline void V128_FN64(sort_pow2_desc_tk)(int64_t *p, long long n) { V128_FN64(sort_pow2)(p, n, 1); }
static inline void V128_FN64(merge_pow2_asc_tk)(int64_t *p, long long n) { V128_FN64(V_pow2)(p, n, 0); }

#define TOPK_PFX            V128_PFX64
#define TOPK_TY             int64_t
#define TOPK_UTY            uint64_t
#define TOPK_FLOAT_TY       double
#define TOPK_FLOAT_FLIP     V128_FLOAT_FLIP64
#define TOPK_SCALAR_FLIP    ttsort_flip_f64_u64
#define TOPK_VEC            V128_VEC64
#define TOPK_LANES          2
#define TOPK_MAX            INT64_MAX
#define TOPK_LOAD           V128_LOAD64
#define TOPK_STORE          V128_STORE64
#define TOPK_SET1           V128_SET1_64
#define TOPK_XOR            V128_XOR64
#define TOPK_MM             V128_MM64
#define TOPK_VMIN           V128_MIN64
#define TOPK_SCALAR_MM      ttsort_ct_minmax64
#define TOPK_SORT_FULL      V128_PUB(int64)
#define TOPK_SORT_POW2_ASC  V128_FN64(sort_pow2_asc_tk)
#define TOPK_SORT_POW2_DESC V128_FN64(sort_pow2_desc_tk)
#define TOPK_MERGE_POW2_ASC V128_FN64(merge_pow2_asc_tk)
#define TOPK_MERGE_MIN(acc, blk, B) \
    for (long long tt_i = 0; tt_i < (B); tt_i += 2) { \
        V128_VEC64 tt_a = V128_LOAD64((acc) + tt_i), tt_b = V128_LOAD64((blk) + tt_i); \
        V128_MIN64(tt_a, tt_b); \
        V128_STORE64((acc) + tt_i, tt_a); \
    }
#if TTSORT_MAX_STACK_BYTES >= 8192
#define TOPK_STACK_MAX_B    256
#elif TTSORT_MAX_STACK_BYTES >= 4096
#define TOPK_STACK_MAX_B    128
#else
#define TOPK_STACK_MAX_B    32
#endif
#define TOPK_PUB_SMALL      V128_PUB(int64_topk)
#define TOPK_PUB_LARGE      V128_PUB(int64_topk_largest)
#define TOPK_PUB_U_SMALL    V128_PUB(uint64_topk)
#define TOPK_PUB_U_LARGE    V128_PUB(uint64_topk_largest)
#define TOPK_PUB_F_SMALL    V128_PUB(float64_topk)
#define TOPK_PUB_F_LARGE    V128_PUB(float64_topk_largest)
#define TOPK_MASK_ZERO      0ULL
#define TOPK_MASK_ONES      0xFFFFFFFFFFFFFFFFULL
#define TOPK_MASK_SIGN      0x8000000000000000ULL
#define TOPK_MASK_SIGN_INV  0x7FFFFFFFFFFFFFFFULL
#ifdef V128_REGS_32
#define TOPK_REGS_32
#endif
#ifdef V128_PREFER_2X_K4_64
#define TOPK_PREFER_2X_K4
#endif
#include "ttsort_topk_vec.inc"

#if !defined(TTSORT_NO_MALLOC) && TTSORT_MAX_STACK_BYTES >= 2048
#if TTSORT_MAX_STACK_BYTES >= 32768
#define V128_NOALLOC_MAX_N 4096
#elif TTSORT_MAX_STACK_BYTES >= 16384
#define V128_NOALLOC_MAX_N 2048
#else
#define V128_NOALLOC_MAX_N 256
#endif

static void V128_FN64(sort_pow2_noalloc)(int64_t *x, long long n, int down) {
    if (n <= V128_NOALLOC_MAX_N) { V128_FN64(sort_pow2)(x, n, down); return; }
    long long h = n >> 1;
    V128_FN64(sort_pow2_noalloc)(x, h, !down);
    V128_FN64(sort_pow2_noalloc)(x + h, h, down);
    V128_FN64(V_pow2)(x, n, down);
}

static void V128_FN64(sort_int64_noalloc)(int64_t *x, long long n) {
    if (n <= V128_NOALLOC_MAX_N) { V128_PUB(int64)(x, n); return; }
    if (!(n & (n - 1))) { V128_FN64(sort_pow2_noalloc)(x, n, 0); return; }
    long long q = 4;
    while (q < n - q) q <<= 1;
    V128_FN64(sort_pow2_noalloc)(x, q, 1);
    V128_FN64(sort_int64_noalloc)(x + q, n - q);
    V128_FN64(V_sort)(x, q, n);
}

#define V128_KV_SORT_INT64 V128_FN64(sort_int64_noalloc)
#else
#define V128_KV_SORT_INT64 V128_PUB(int64)
#endif

/* Native SIMD aux templates (e.g. NEON); pure-scalar backends share portable slots in dispatch. */
#if V128_AUX_BACKEND != 1
#define CMP_PFX       V128_B
#define CMP_BACKEND   V128_AUX_BACKEND
#include "ttsort_compact.inc"

#define SEL_PFX       V128_B
#define SEL_BACKEND   V128_AUX_BACKEND
#include "ttsort_select.inc"

#define KV_PFX        V128_B
#define KV_BACKEND    V128_AUX_BACKEND
#define KV_SORT_INT64 V128_KV_SORT_INT64
#include "ttsort_kv.inc"

#if (V128_AUX_BACKEND == 4 || V128_AUX_BACKEND == 5) && TTSORT_MAX_STACK_BYTES >= 2048
#define V128_I16_BACKEND V128_AUX_BACKEND
#include "ttsort_vec128_i16.inc"
#if V128_AUX_BACKEND == 4
#define S16_V_POW2_HOOK         ttn16_V_pow2_hook
#define S16_VPM_SORT_POW2_HOOK  ttn16_vpm_sort_pow2
#define S16_VPM_SORT_3POW2_HOOK ttn16_vpm_sort_3pow2
#define S16_VPM_SORT_PAD_HOOK   ttn16_vpm_sort_pad
#else
#define S16_V_POW2_HOOK         tts16_V_pow2_hook
#define S16_VPM_SORT_POW2_HOOK  tts16_vpm_sort_pow2
#define S16_VPM_SORT_3POW2_HOOK tts16_vpm_sort_3pow2
#define S16_VPM_SORT_PAD_HOOK   tts16_vpm_sort_pad
#endif
#endif

#define S16_PFX       V128_B
#define S16_BACKEND   V128_AUX_BACKEND
#include "ttsort_16.inc"
#ifdef V128_I16_BACKEND
#undef V128_I16_BACKEND
#endif

#define S128_PFX      V128_B
#define S128_BACKEND  V128_AUX_BACKEND
#include "ttsort_128.inc"
#else
/* Only emit 32+32 packed topk_kv/argtopk (uses this backend's SIMD int64 sort). */
#define KV_PFX        V128_B
#define KV_BACKEND    1
#define KV_SORT_INT64 V128_KV_SORT_INT64
#define KV_PK32_ONLY  1
#include "ttsort_kv.inc"
#endif

#endif /* TTSORT_SUPERCOP_ONLY */

#undef V128_CAT2
#undef V128_CAT
#undef V128_FN32
#undef V128_FN64
#undef V128_PUB
#undef V128_AINLINE
#undef V128_B
#undef V128_PFX32
#undef V128_PFX32U
#undef V128_PFX32F
#undef V128_PFX64
#ifdef V128_PFX64U
#undef V128_PFX64U
#endif
#undef V128_PFX64F
#ifdef V128_VEC
#undef V128_VEC
#endif
#undef V128_VEC32
#undef V128_VEC32U
#undef V128_VEC64
#ifdef V128_VEC64U
#undef V128_VEC64U
#endif
#undef V128_LOAD32
#undef V128_STORE32
#undef V128_LOAD32U
#undef V128_STORE32U
#undef V128_LOAD64
#undef V128_STORE64
#ifdef V128_LOAD64U
#undef V128_LOAD64U
#endif
#ifdef V128_STORE64U
#undef V128_STORE64U
#endif
#undef V128_SET1_32
#undef V128_SET1_32U
#undef V128_SET1_64
#ifdef V128_SET1_64U
#undef V128_SET1_64U
#endif
#ifdef V128_XOR
#undef V128_XOR
#endif
#undef V128_XOR32
#undef V128_XOR32U
#undef V128_XOR64
#ifdef V128_XOR64U
#undef V128_XOR64U
#endif
#undef V128_NOT32
#undef V128_NOT32U
#undef V128_MM32
#undef V128_MM32U
#undef V128_MM64
#ifdef V128_MM64U
#undef V128_MM64U
#endif
#undef V128_MIN32
#undef V128_MIN64
#undef V128_REV4_32
#undef V128_REV4_32U
#undef V128_REV2_64
#ifdef V128_REV2_64U
#undef V128_REV2_64U
#endif
#undef V128_SWAP_PAIRS32
#undef V128_SWAP_PAIRS32U
#undef V128_SWAP_HALVES32
#undef V128_SWAP_HALVES32U
#undef V128_TRN1_32
#undef V128_TRN2_32
#undef V128_TRN1_32U
#undef V128_TRN2_32U
#undef V128_ZIP1_32
#undef V128_ZIP2_32
#undef V128_ZIP1_32U
#undef V128_ZIP2_32U
#undef V128_ZIP1_64
#undef V128_ZIP2_64
#ifdef V128_ZIP1_64U
#undef V128_ZIP1_64U
#endif
#ifdef V128_ZIP2_64U
#undef V128_ZIP2_64U
#endif
#undef V128_ZIP1_64_32
#undef V128_ZIP2_64_32
#undef V128_ZIP1_64_32U
#undef V128_ZIP2_64_32U
#ifdef V128_EXT32
#undef V128_EXT32
#endif
#ifdef V128_EXT32U
#undef V128_EXT32U
#endif
#ifdef V128_GET_LANE32
#undef V128_GET_LANE32
#endif
#ifdef V128_GET_LANE32U
#undef V128_GET_LANE32U
#endif
#ifdef V128_SET_LANE32
#undef V128_SET_LANE32
#endif
#ifdef V128_SET_LANE32U
#undef V128_SET_LANE32U
#endif
#undef V128_TAIL_LOAD32
#undef V128_TAIL_STORE32
#undef V128_TAIL_LOAD32U
#undef V128_TAIL_STORE32U
#undef V128_TAIL_LOAD64
#undef V128_TAIL_STORE64
#ifdef V128_TAIL_LOAD64_XOR
#undef V128_TAIL_LOAD64_XOR
#endif
#ifdef V128_TAIL_LOAD64U
#undef V128_TAIL_LOAD64U
#endif
#ifdef V128_TAIL_STORE64U
#undef V128_TAIL_STORE64U
#endif
#undef V128_LOAD_TAIL32
#undef V128_STORE_TAIL32
#undef V128_LOAD_TAIL32U
#undef V128_STORE_TAIL32U
#undef V128_FLOAT_FLIP32
#undef V128_FLOAT_FLIP64
#undef V128_AUX_BACKEND
#ifdef V128_REGS_32
#undef V128_REGS_32
#endif
#ifdef V128_PREFER_2X_K4_64
#undef V128_PREFER_2X_K4_64
#endif
#ifdef V128_NATIVE_U64
#undef V128_NATIVE_U64
#endif
#ifdef V128_SPLIT_EO32
#undef V128_SPLIT_EO32
#endif
#ifdef V128_R1_32
#undef V128_R1_32
#endif
#ifdef V128_R2_32
#undef V128_R2_32
#endif
#ifdef V128_R1_32U
#undef V128_R1_32U
#endif
#ifdef V128_R2_32U
#undef V128_R2_32U
#endif
#ifdef V128_R1_64
#undef V128_R1_64
#endif
#ifdef V128_R1_64U
#undef V128_R1_64U
#endif
#ifdef TOPK_PFX
#undef TOPK_PFX
#undef TOPK_TY
#undef TOPK_UTY
#undef TOPK_VEC
#undef TOPK_LANES
#undef TOPK_MAX
#undef TOPK_LOAD
#undef TOPK_STORE
#undef TOPK_SET1
#undef TOPK_XOR
#undef TOPK_MM
#undef TOPK_VMIN
#undef TOPK_SCALAR_MM
#undef TOPK_SORT_FULL
#undef TOPK_SORT_POW2_ASC
#undef TOPK_SORT_POW2_DESC
#undef TOPK_MERGE_POW2_ASC
#undef TOPK_MERGE_MIN
#undef TOPK_STACK_MAX_B
#undef TOPK_PUB_SMALL
#undef TOPK_PUB_LARGE
#undef TOPK_PUB_U_SMALL
#undef TOPK_PUB_U_LARGE
#undef TOPK_PUB_F_SMALL
#undef TOPK_PUB_F_LARGE
#ifdef KV_PK32_ONLY
#undef KV_PK32_ONLY
#endif
#undef TOPK_MASK_ZERO
#undef TOPK_MASK_ONES
#undef TOPK_MASK_SIGN
#undef TOPK_MASK_SIGN_INV
#undef TOPK_FLOAT_TY
#undef TOPK_FLOAT_FLIP
#undef TOPK_SCALAR_FLIP
#ifdef TOPK_REGS_32
#undef TOPK_REGS_32
#endif
#ifdef TOPK_PREFER_2X_K4
#undef TOPK_PREFER_2X_K4
#endif
#ifdef CMP_PFX
#undef CMP_PFX
#undef CMP_BACKEND
#endif
#ifdef SEL_PFX
#undef SEL_PFX
#undef SEL_BACKEND
#endif
#ifdef KV_PFX
#undef KV_PFX
#undef KV_BACKEND
#undef KV_SORT_INT64
#endif
#ifdef S16_PFX
#undef S16_PFX
#undef S16_BACKEND
#endif
#ifdef S128_PFX
#undef S128_PFX
#undef S128_BACKEND
#endif
#endif /* TOPK_PFX */
#ifdef V128_NOALLOC_MAX_N
#undef V128_NOALLOC_MAX_N
#endif
#ifdef V128_KV_SORT_INT64
#undef V128_KV_SORT_INT64
#endif
#ifdef V128_STORE4_32
#undef V128_STORE4_32
#endif
#ifdef V128_STORE4_32U
#undef V128_STORE4_32U
#endif
#ifdef V128_STORE2_64
#undef V128_STORE2_64
#endif
#ifdef V128_STORE2_64U
#undef V128_STORE2_64U
#endif
