/*
 * Parameterized 128-bit SIMD 32-bit sorting engine (int32x4 or native uint32x4).
 *
 * Included by ttsort_vec128.inc for signed int32_t and native unsigned uint32_t.
 */

#define V32_CAT2(a, b) a##_##b
#define V32_CAT(a, b)  V32_CAT2(a, b)
#define V32_FN(name)   V32_CAT(V32_PFX, name)
#define V32_PUB(name)  V32_CAT(ttsort, V32_CAT(V32_B, name))
#ifdef V32_NATIVE_UINT
#define V32_PUB_SORT   V32_PUB(uint32)
#else
#define V32_PUB_SORT   V32_PUB(int32)
#endif
#define V32_SMM(a, b)  V32_SCALAR_MM(&(a), &(b))
#if defined(__GNUC__) || defined(__clang__)
#define V32_BARRIER() __asm__ volatile("" ::: "memory")
#else
#define V32_BARRIER() ((void)0)
#endif

#define VPM_PFX     V32_PFX
#define VPM_TY      V32_TY
#define VPM_VEC     V32_VEC
#define VPM_LOAD    V32_LOAD
#define VPM_STORE   V32_STORE
#define VPM_MM      V32_MM
#define VPM_REV     V32_REV4
#define VPM_LANES   4
#define VPM_EMIT_3X 1
#ifdef V32_REGS_32
#define VPM_REGS_32 1
#endif
#if TTSORT_MAX_STACK_BYTES < 2048
#define VPM_REVERSE_ONLY 1
#endif
#include "ttsort_vpm.inc"

#define LM_PFX           V32_PFX
#define LM_TY            V32_TY
#define LM_VEC           V32_VEC
#define LM_LOAD          V32_LOAD
#define LM_STORE         V32_STORE
#define LM_MM            V32_MM
#define LM_SCALAR_MM     V32_SCALAR_MM
#define LM_TAIL_LOAD     V32_TAIL_LOAD
#define LM_TAIL_STORE    V32_TAIL_STORE
#define LM_LANES         4
#ifdef V32_REGS_32
#define LM_MIN_Q         64
#define LM_SMALL_V_DECLS static void V32_FN(V_8to16)(V32_TY *x, long long n); \
    static void V32_FN(V_16to32)(V32_TY *x, long long n); \
    static void V32_FN(V_32to64)(V32_TY *x, long long n);
#define LM_SMALL_V_HOOK  if (q == 8)  { V32_FN(V_8to16)(x, n); return; } \
    if (q == 16) { V32_FN(V_16to32)(x, n); return; } \
    if (q == 32) { V32_FN(V_32to64)(x, n); return; }
#else
#define LM_MIN_Q         32
#define LM_SMALL_V_DECLS static void V32_FN(V_8to16)(V32_TY *x, long long n); \
    static void V32_FN(V_16to32)(V32_TY *x, long long n);
#define LM_SMALL_V_HOOK  if (q == 8)  { V32_FN(V_8to16)(x, n); return; } \
    if (q == 16) { V32_FN(V_16to32)(x, n); return; }
#endif
#include "ttsort_merge.inc"

V128_AINLINE V32_VEC V32_FN(V_4_reg)(V32_VEC v) {
    V32_VEC lo = v, hi = V32_SWAP_HALVES(v);
    V32_MM(lo, hi);
    v = V32_ZIP1_64(lo, hi);
    lo = v; hi = V32_SWAP_PAIRS(v);
    V32_MM(lo, hi);
    return V32_TRN1(lo, hi);
}

V128_AINLINE V32_VEC V32_FN(sort_4_reg)(V32_VEC v) {
    V32_VEC lo = v, hi = V32_SWAP_PAIRS(v);
    V32_MM(lo, hi);
    V32_VEC a = V32_TRN1(lo, hi);
    V32_VEC b = V32_TRN1(hi, lo);
    return V32_FN(V_4_reg)(V32_ZIP1_64(a, V32_SWAP_HALVES(b)));
}

V128_AINLINE void V32_FN(r1)(V32_VEC *vk, V32_VEC *vm) {
#ifdef V32_R1
    V32_R1(vk, vm);
#else
    V32_VEC lo = *vk, hi = V32_SWAP_PAIRS(*vm);
    V32_MM(lo, hi);
    *vk = V32_TRN1(lo, V32_SWAP_PAIRS(hi));
    *vm = V32_SWAP_PAIRS(V32_TRN1(hi, V32_SWAP_PAIRS(lo)));
#endif
}

V128_AINLINE void V32_FN(r2)(V32_VEC *vk, V32_VEC *vm) {
#ifdef V32_R2
    V32_R2(vk, vm);
#else
    V32_VEC lo = *vk, hi = V32_REV4(*vm);
    V32_MM(lo, hi);
    V32_VEC nk = V32_ZIP1_64(lo, V32_SWAP_HALVES(hi));
    V32_VEC nm = V32_REV4(V32_ZIP1_64(hi, V32_SWAP_HALVES(lo)));
    V32_VEC klo = nk, khi = V32_SWAP_PAIRS(nk);
    V32_MM(klo, khi);
    *vk = V32_TRN1(klo, khi);
    V32_VEC mlo = nm, mhi = V32_SWAP_PAIRS(nm);
    V32_MM(mlo, mhi);
    *vm = V32_TRN1(mlo, mhi);
#endif
}

#define V32_V_FINISH_PAIR(a, b, down) do { \
    V32_VEC v32_t0 = V32_ZIP1_64((a), (b)), v32_t1 = V32_ZIP2_64((a), (b)); \
    if (!(down)) { V32_MM(v32_t0, v32_t1); } else { V32_MM(v32_t1, v32_t0); } \
    V32_VEC v32_u0 = V32_TRN1(v32_t0, v32_t1), v32_u1 = V32_TRN2(v32_t0, v32_t1); \
    if (!(down)) { V32_MM(v32_u0, v32_u1); } else { V32_MM(v32_u1, v32_u0); } \
    (a) = V32_ZIP1(v32_u0, v32_u1); (b) = V32_ZIP2(v32_u0, v32_u1); \
} while (0)

#define V32_TRANSPOSE4(r0, r1, r2, r3) do { \
    V32_VEC v32_t0 = V32_TRN1((r0), (r1)), v32_t1 = V32_TRN2((r0), (r1)); \
    V32_VEC v32_t2 = V32_TRN1((r2), (r3)), v32_t3 = V32_TRN2((r2), (r3)); \
    (r0) = V32_ZIP1_64(v32_t0, v32_t2); \
    (r1) = V32_ZIP1_64(v32_t1, v32_t3); \
    (r2) = V32_ZIP2_64(v32_t0, v32_t2); \
    (r3) = V32_ZIP2_64(v32_t1, v32_t3); \
} while (0)

#ifdef V32_STORE4
/* Hardware-interleaved 4x4 bitonic finish (NEON vst4q): replaces 2x V_FINISH_PAIR
 * + 4x vst1q (28 insns) with TRANSPOSE4 + 4 MM + 1 st4 (17 insns, -39%). */
#define V32_FINISH4_STORE(p, a, b, c, d, down) do { \
    V32_TRANSPOSE4((a), (b), (c), (d)); \
    if (!(down)) { \
        V32_MM((a), (c)); V32_MM((b), (d)); \
        V32_MM((a), (b)); V32_MM((c), (d)); \
    } else { \
        V32_MM((c), (a)); V32_MM((d), (b)); \
        V32_MM((b), (a)); V32_MM((d), (c)); \
    } \
    V32_STORE4((p), (a), (b), (c), (d)); \
} while (0)
#else
#define V32_FINISH4_STORE(p, a, b, c, d, down) do { \
    V32_V_FINISH_PAIR((a), (b), (down)); \
    V32_V_FINISH_PAIR((c), (d), (down)); \
    V32_STORE((p) + 0, (a)); V32_STORE((p) + 4, (b)); \
    V32_STORE((p) + 8, (c)); V32_STORE((p) + 12, (d)); \
} while (0)
#endif

TTSORT_NOINLINE static void V32_FN(sort_8)(V32_TY *x, int down) {
    V32_VEC v0 = V32_LOAD(x), v1 = V32_LOAD(x + 4);
    V32_MM(v0, v1);
    V32_FN(r1)(&v0, &v1); V32_MM(v0, v1);
    V32_FN(r2)(&v0, &v1); V32_MM(v0, v1);
    V32_VEC o0 = V32_ZIP1(v0, v1), o1 = V32_ZIP2(v0, v1);
    if (!down) { V32_STORE(x, o0); V32_STORE(x + 4, o1); }
    else       { V32_STORE(x, V32_REV4(o1)); V32_STORE(x + 4, V32_REV4(o0)); }
}

#if defined(V32_SPLIT_EO) && !defined(V32_REGS_32)
#define V32_UNMIX(a, b, o0, o1) do { \
    V32_VEC v32_u0 = V32_ZIP1((a), (b)), v32_u1 = V32_ZIP2((a), (b)); \
    (o0) = V32_ZIP1_64(v32_u0, v32_u1); \
    (o1) = V32_ZIP2_64(v32_u0, v32_u1); \
} while (0)

TTSORT_NOINLINE static void V32_FN(sort_16)(V32_TY *x, int down) {
    V32_VEC v0 = V32_LOAD(x + 0), v1 = V32_LOAD(x + 4);
    V32_VEC v2 = V32_LOAD(x + 8), v3 = V32_LOAD(x + 12);
    V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v0, v2); V32_MM(v1, v3); V32_MM(v1, v2);
    v3 = V32_SWAP_PAIRS(v3); V32_MM(v0, v3);
    v1 = V32_SWAP_PAIRS(v1); V32_MM(v2, v1);
    V32_MM(v0, v2); V32_MM(v1, v3);
    V32_SPLIT_EO(v0, v2); V32_MM(v0, v2);
    V32_SPLIT_EO(v1, v3); V32_MM(v1, v3);
    v3 = V32_REV4(v3); V32_MM(v0, v3);
    v2 = V32_REV4(v2); V32_MM(v1, v2);
    V32_MM(v0, v1); V32_MM(v2, v3);
    { V32_VEC t = V32_ZIP1_64(v0, v1); v1 = V32_ZIP2_64(v0, v1); v0 = t; V32_MM(v0, v1); }
    { V32_VEC t = V32_ZIP1_64(v2, v3); v3 = V32_ZIP2_64(v2, v3); v2 = t; V32_MM(v2, v3); }
    V32_SPLIT_EO(v0, v1); V32_MM(v0, v1);
    V32_SPLIT_EO(v2, v3); V32_MM(v2, v3);
    V32_VEC o0, o1, o2, o3;
    V32_UNMIX(v0, v1, o0, o1);
    V32_UNMIX(v2, v3, o2, o3);
    if (!down) {
        V32_STORE(x + 0, o0); V32_STORE(x + 4, o1);
        V32_STORE(x + 8, o2); V32_STORE(x + 12, o3);
    } else {
        V32_STORE(x + 0, V32_REV4(o3)); V32_STORE(x + 4, V32_REV4(o2));
        V32_STORE(x + 8, V32_REV4(o1)); V32_STORE(x + 12, V32_REV4(o0));
    }
}

TTSORT_NOINLINE static void V32_FN(sort_8to16)(V32_TY *x, long long n) {
    V32_VEC v0 = V32_LOAD(x + 0), v1 = V32_LOAD(x + 4);
    V32_VEC v2 = V32_LOAD_TAIL(x, 8, n), v3 = V32_LOAD_TAIL(x, 12, n);
    V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v0, v2); V32_MM(v1, v3); V32_MM(v1, v2);
    v3 = V32_SWAP_PAIRS(v3); V32_MM(v0, v3);
    v1 = V32_SWAP_PAIRS(v1); V32_MM(v2, v1);
    V32_MM(v0, v2); V32_MM(v1, v3);
    V32_SPLIT_EO(v0, v2); V32_MM(v0, v2);
    V32_SPLIT_EO(v1, v3); V32_MM(v1, v3);
    v3 = V32_REV4(v3); V32_MM(v0, v3);
    v2 = V32_REV4(v2); V32_MM(v1, v2);
    V32_MM(v0, v1); V32_MM(v2, v3);
    { V32_VEC t = V32_ZIP1_64(v0, v1); v1 = V32_ZIP2_64(v0, v1); v0 = t; V32_MM(v0, v1); }
    { V32_VEC t = V32_ZIP1_64(v2, v3); v3 = V32_ZIP2_64(v2, v3); v2 = t; V32_MM(v2, v3); }
    V32_SPLIT_EO(v0, v1); V32_MM(v0, v1);
    V32_SPLIT_EO(v2, v3); V32_MM(v2, v3);
    V32_VEC o0, o1, o2, o3;
    V32_UNMIX(v0, v1, o0, o1);
    V32_UNMIX(v2, v3, o2, o3);
    V32_STORE_TAIL(x, 12, n, o3); V32_STORE_TAIL(x, 8, n, o2);
    V32_STORE(x + 4, o1); V32_STORE(x + 0, o0);
}

#define V32_SORT32_CORE(x, o0, o1, o2, o3, o4, o5, o6, o7) do { \
    V32_VEC v0 = V32_LOAD((x) + 0),  v1 = V32_LOAD((x) + 4); \
    V32_VEC v2 = V32_LOAD((x) + 8),  v3 = V32_LOAD((x) + 12); \
    V32_VEC v4 = V32_LOAD((x) + 16), v5 = V32_LOAD((x) + 20); \
    V32_VEC v6 = V32_LOAD((x) + 24), v7 = V32_LOAD((x) + 28); \
    V32_MM(v0, v2); V32_MM(v1, v3); V32_MM(v4, v6); V32_MM(v5, v7); \
    V32_MM(v0, v4); V32_MM(v1, v5); V32_MM(v2, v6); V32_MM(v3, v7); \
    V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v4, v5); V32_MM(v6, v7); \
    V32_MM(v2, v4); V32_MM(v3, v5); V32_MM(v1, v4); V32_MM(v3, v6); \
    V32_MM(v1, v2); V32_MM(v3, v4); V32_MM(v5, v6); \
    v7 = V32_SWAP_PAIRS(v7); V32_MM(v0, v7); \
    v1 = V32_SWAP_PAIRS(v1); V32_MM(v6, v1); \
    v5 = V32_SWAP_PAIRS(v5); V32_MM(v2, v5); \
    v3 = V32_SWAP_PAIRS(v3); V32_MM(v4, v3); \
    V32_MM(v0, v4); V32_MM(v1, v5); V32_MM(v2, v6); V32_MM(v3, v7); \
    V32_MM(v0, v2); V32_MM(v1, v3); V32_MM(v4, v6); V32_MM(v5, v7); \
    V32_SPLIT_EO(v0, v2); V32_MM(v0, v2); \
    V32_SPLIT_EO(v4, v6); V32_MM(v4, v6); \
    V32_SPLIT_EO(v1, v3); V32_MM(v1, v3); \
    V32_SPLIT_EO(v5, v7); V32_MM(v5, v7); \
    v7 = V32_REV4(v7); V32_MM(v0, v7); \
    v6 = V32_REV4(v6); V32_MM(v1, v6); \
    v2 = V32_REV4(v2); V32_MM(v5, v2); \
    v3 = V32_REV4(v3); V32_MM(v4, v3); \
    V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v4, v5); V32_MM(v6, v7); \
    V32_MM(v0, v4); V32_MM(v1, v5); V32_MM(v2, v6); V32_MM(v3, v7); \
    { V32_VEC v32_z = V32_ZIP1_64(v0, v4); v4 = V32_ZIP2_64(v0, v4); v0 = v32_z; V32_MM(v0, v4); } \
    { V32_VEC v32_z = V32_ZIP1_64(v1, v5); v5 = V32_ZIP2_64(v1, v5); v1 = v32_z; V32_MM(v1, v5); } \
    { V32_VEC v32_z = V32_ZIP1_64(v2, v6); v6 = V32_ZIP2_64(v2, v6); v2 = v32_z; V32_MM(v2, v6); } \
    { V32_VEC v32_z = V32_ZIP1_64(v3, v7); v7 = V32_ZIP2_64(v3, v7); v3 = v32_z; V32_MM(v3, v7); } \
    V32_SPLIT_EO(v0, v4); V32_MM(v0, v4); \
    V32_SPLIT_EO(v1, v5); V32_MM(v1, v5); \
    V32_SPLIT_EO(v2, v6); V32_MM(v2, v6); \
    V32_SPLIT_EO(v3, v7); V32_MM(v3, v7); \
    V32_UNMIX(v0, v4, (o0), (o1)); \
    V32_UNMIX(v1, v5, (o2), (o3)); \
    V32_UNMIX(v2, v6, (o4), (o5)); \
    V32_UNMIX(v3, v7, (o6), (o7)); \
} while (0)

static void V32_FN(V_32)(V32_TY *x, int down);

TTSORT_NOINLINE static void V32_FN(sort_32)(V32_TY *x, int down) {
    V32_VEC o0, o1, o2, o3, o4, o5, o6, o7;
    V32_SORT32_CORE(x, o0, o1, o2, o3, o4, o5, o6, o7);
    if (!down) {
        V32_STORE(x + 0,  o0); V32_STORE(x + 4,  o1);
        V32_STORE(x + 8,  o2); V32_STORE(x + 12, o3);
        V32_STORE(x + 16, o4); V32_STORE(x + 20, o5);
        V32_STORE(x + 24, o6); V32_STORE(x + 28, o7);
    } else {
        V32_STORE(x + 0,  V32_REV4(o7)); V32_STORE(x + 4,  V32_REV4(o6));
        V32_STORE(x + 8,  V32_REV4(o5)); V32_STORE(x + 12, V32_REV4(o4));
        V32_STORE(x + 16, V32_REV4(o3)); V32_STORE(x + 20, V32_REV4(o2));
        V32_STORE(x + 24, V32_REV4(o1)); V32_STORE(x + 28, V32_REV4(o0));
    }
}

/* Fused zero-spill 64-element sort for 16-reg SSE4.2: keeps x[0..31] in v0..v7
 * across sort_32 + stride-32 + V_32, eliminating 8 stores, 8 loads, and 2 calls. */
TTSORT_NOINLINE static void V32_FN(sort_64)(V32_TY *x, int down) {
    V32_FN(sort_32)(x + 32, down);
    V32_VEC o0, o1, o2, o3, o4, o5, o6, o7, t;
    V32_SORT32_CORE(x, o0, o1, o2, o3, o4, o5, o6, o7);
    if (!down) {
        V32_VEC v0 = V32_REV4(o7), v1 = V32_REV4(o6), v2 = V32_REV4(o5), v3 = V32_REV4(o4);
        V32_VEC v4 = V32_REV4(o3), v5 = V32_REV4(o2), v6 = V32_REV4(o1), v7 = V32_REV4(o0);
        t = V32_LOAD(x + 32); V32_MM(v0, t); V32_STORE(x + 32, t);
        t = V32_LOAD(x + 36); V32_MM(v1, t); V32_STORE(x + 36, t);
        t = V32_LOAD(x + 40); V32_MM(v2, t); V32_STORE(x + 40, t);
        t = V32_LOAD(x + 44); V32_MM(v3, t); V32_STORE(x + 44, t);
        t = V32_LOAD(x + 48); V32_MM(v4, t); V32_STORE(x + 48, t);
        t = V32_LOAD(x + 52); V32_MM(v5, t); V32_STORE(x + 52, t);
        t = V32_LOAD(x + 56); V32_MM(v6, t); V32_STORE(x + 56, t);
        t = V32_LOAD(x + 60); V32_MM(v7, t); V32_STORE(x + 60, t);
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" ::: "memory");
#endif
        V32_MM(v0, v4); V32_MM(v1, v5); V32_MM(v2, v6); V32_MM(v3, v7);
        V32_MM(v0, v2); V32_MM(v1, v3); V32_MM(v4, v6); V32_MM(v5, v7);
        V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v4, v5); V32_MM(v6, v7);
        V32_V_FINISH_PAIR(v0, v1, 0); V32_V_FINISH_PAIR(v2, v3, 0);
        V32_V_FINISH_PAIR(v4, v5, 0); V32_V_FINISH_PAIR(v6, v7, 0);
        V32_STORE(x + 0,  v0); V32_STORE(x + 4,  v1);
        V32_STORE(x + 8,  v2); V32_STORE(x + 12, v3);
        V32_STORE(x + 16, v4); V32_STORE(x + 20, v5);
        V32_STORE(x + 24, v6); V32_STORE(x + 28, v7);
    } else {
        t = V32_LOAD(x + 32); V32_MM(t, o0); V32_STORE(x + 32, t);
        t = V32_LOAD(x + 36); V32_MM(t, o1); V32_STORE(x + 36, t);
        t = V32_LOAD(x + 40); V32_MM(t, o2); V32_STORE(x + 40, t);
        t = V32_LOAD(x + 44); V32_MM(t, o3); V32_STORE(x + 44, t);
        t = V32_LOAD(x + 48); V32_MM(t, o4); V32_STORE(x + 48, t);
        t = V32_LOAD(x + 52); V32_MM(t, o5); V32_STORE(x + 52, t);
        t = V32_LOAD(x + 56); V32_MM(t, o6); V32_STORE(x + 56, t);
        t = V32_LOAD(x + 60); V32_MM(t, o7); V32_STORE(x + 60, t);
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" ::: "memory");
#endif
        V32_MM(o4, o0); V32_MM(o5, o1); V32_MM(o6, o2); V32_MM(o7, o3);
        V32_MM(o2, o0); V32_MM(o3, o1); V32_MM(o6, o4); V32_MM(o7, o5);
        V32_MM(o1, o0); V32_MM(o3, o2); V32_MM(o5, o4); V32_MM(o7, o6);
        V32_V_FINISH_PAIR(o0, o1, 1); V32_V_FINISH_PAIR(o2, o3, 1);
        V32_V_FINISH_PAIR(o4, o5, 1); V32_V_FINISH_PAIR(o6, o7, 1);
        V32_STORE(x + 0,  o0); V32_STORE(x + 4,  o1);
        V32_STORE(x + 8,  o2); V32_STORE(x + 12, o3);
        V32_STORE(x + 16, o4); V32_STORE(x + 20, o5);
        V32_STORE(x + 24, o6); V32_STORE(x + 28, o7);
    }
    V32_FN(V_32)(x + 32, down);
}
#undef V32_SORT32_CORE
#undef V32_UNMIX
#else
TTSORT_NOINLINE static void V32_FN(sort_16)(V32_TY *x, int down) {
    V32_VEC v0 = V32_LOAD(x + 0), v1 = V32_LOAD(x + 4);
    V32_VEC v2 = V32_LOAD(x + 8), v3 = V32_LOAD(x + 12);
    if (down) {
        v0 = V32_NOT(v0); v1 = V32_NOT(v1);
        v2 = V32_NOT(v2); v3 = V32_NOT(v3);
    }
    V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v0, v2); V32_MM(v1, v3); V32_MM(v1, v2);
    v2 = V32_SWAP_PAIRS(v2); v3 = V32_SWAP_PAIRS(v3);
    V32_MM(v1, v2); V32_MM(v0, v3);
    v0 = V32_SWAP_PAIRS(v0); v3 = V32_SWAP_PAIRS(v3);
    V32_MM(v1, v0); V32_MM(v2, v3);
    V32_VEC a0 = V32_TRN1(v1, v0), a1 = V32_TRN2(v1, v0);
    V32_VEC a2 = V32_TRN1(v2, v3), a3 = V32_TRN2(v2, v3);
    V32_MM(a0, a1); V32_MM(a2, a3);
    a3 = V32_REV4(a3); a1 = V32_REV4(a1);
    V32_MM(a0, a3); V32_MM(a2, a1);
    V32_MM(a0, a2); V32_MM(a3, a1);
    V32_VEC b0 = V32_TRN1(a0, a2), b1 = V32_TRN2(a0, a2);
    V32_VEC b2 = V32_TRN1(a3, a1), b3 = V32_TRN2(a3, a1);
    V32_MM(b0, b1); V32_MM(b2, b3);
    V32_VEC c0 = V32_ZIP1_64(b0, b1), c1 = V32_ZIP2_64(b0, b1);
    V32_VEC c2 = V32_ZIP1_64(b2, b3), c3 = V32_ZIP2_64(b2, b3);
    V32_MM(c0, c1); V32_MM(c2, c3);
    v0 = V32_TRN1(c0, c1); v1 = V32_TRN2(c0, c1);
    v2 = V32_TRN1(c2, c3); v3 = V32_TRN2(c2, c3);
    if (down) {
        v0 = V32_NOT(v0); v1 = V32_NOT(v1);
        v2 = V32_NOT(v2); v3 = V32_NOT(v3);
    }
    V32_STORE(x + 0, v0); V32_STORE(x + 4, v1);
    V32_STORE(x + 8, v2); V32_STORE(x + 12, v3);
}

TTSORT_NOINLINE static void V32_FN(sort_8to16)(V32_TY *x, long long n) {
    V32_VEC v0 = V32_LOAD(x + 0), v1 = V32_LOAD(x + 4);
    V32_VEC v2 = V32_LOAD_TAIL(x, 8, n), v3 = V32_LOAD_TAIL(x, 12, n);
    V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v0, v2); V32_MM(v1, v3); V32_MM(v1, v2);
    v2 = V32_SWAP_PAIRS(v2); v3 = V32_SWAP_PAIRS(v3);
    V32_MM(v1, v2); V32_MM(v0, v3);
    v0 = V32_SWAP_PAIRS(v0); v3 = V32_SWAP_PAIRS(v3);
    V32_MM(v1, v0); V32_MM(v2, v3);
    V32_VEC a0 = V32_TRN1(v1, v0), a1 = V32_TRN2(v1, v0);
    V32_VEC a2 = V32_TRN1(v2, v3), a3 = V32_TRN2(v2, v3);
    V32_MM(a0, a1); V32_MM(a2, a3);
    a3 = V32_REV4(a3); a1 = V32_REV4(a1);
    V32_MM(a0, a3); V32_MM(a2, a1);
    V32_MM(a0, a2); V32_MM(a3, a1);
    V32_VEC b0 = V32_TRN1(a0, a2), b1 = V32_TRN2(a0, a2);
    V32_VEC b2 = V32_TRN1(a3, a1), b3 = V32_TRN2(a3, a1);
    V32_MM(b0, b1); V32_MM(b2, b3);
    V32_VEC c0 = V32_ZIP1_64(b0, b1), c1 = V32_ZIP2_64(b0, b1);
    V32_VEC c2 = V32_ZIP1_64(b2, b3), c3 = V32_ZIP2_64(b2, b3);
    V32_MM(c0, c1); V32_MM(c2, c3);
    v0 = V32_TRN1(c0, c1); v1 = V32_TRN2(c0, c1);
    v2 = V32_TRN1(c2, c3); v3 = V32_TRN2(c2, c3);
    V32_STORE_TAIL(x, 12, n, v3); V32_STORE_TAIL(x, 8, n, v2);
    V32_STORE(x + 4, v1); V32_STORE(x + 0, v0);
}
#endif

#ifdef V32_REGS_32
TTSORT_NOINLINE static void V32_FN(sort_32)(V32_TY *x, int down) {
    V32_VEC v0 = V32_LOAD(x + 0),  v1 = V32_LOAD(x + 4);
    V32_VEC v2 = V32_LOAD(x + 8),  v3 = V32_LOAD(x + 12);
    V32_VEC v4 = V32_LOAD(x + 16), v5 = V32_LOAD(x + 20);
    V32_VEC v6 = V32_LOAD(x + 24), v7 = V32_LOAD(x + 28);
    if (down) {
        v0 = V32_NOT(v0); v1 = V32_NOT(v1); v2 = V32_NOT(v2); v3 = V32_NOT(v3);
        v4 = V32_NOT(v4); v5 = V32_NOT(v5); v6 = V32_NOT(v6); v7 = V32_NOT(v7);
    }
    V32_MM(v0, v2); V32_MM(v1, v3); V32_MM(v4, v6); V32_MM(v5, v7);
    V32_MM(v0, v4); V32_MM(v1, v5); V32_MM(v2, v6); V32_MM(v3, v7);
    V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v4, v5); V32_MM(v6, v7);
    V32_MM(v2, v4); V32_MM(v3, v5); V32_MM(v1, v4); V32_MM(v3, v6);
    V32_MM(v1, v2); V32_MM(v3, v4); V32_MM(v5, v6);
    V32_TRANSPOSE4(v0, v1, v2, v3);
    V32_TRANSPOSE4(v4, v5, v6, v7);
    V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v0, v2); V32_MM(v1, v3);
    V32_MM(v1, v2); V32_MM(v4, v5); V32_MM(v6, v7); V32_MM(v4, v6);
    V32_MM(v5, v7); V32_MM(v5, v6); V32_MM(v2, v4); V32_MM(v3, v5);
    V32_MM(v1, v2); V32_MM(v3, v4); V32_MM(v5, v6);
    V32_VEC eh0 = V32_ZIP1_64(v0, v1), oh0 = V32_ZIP2_64(v0, v1);
    V32_VEC eh1 = V32_ZIP1_64(v2, v3), oh1 = V32_ZIP2_64(v2, v3);
    V32_VEC eh2 = V32_ZIP1_64(v4, v5), oh2 = V32_ZIP2_64(v4, v5);
    V32_VEC eh3 = V32_ZIP1_64(v6, v7), oh3 = V32_ZIP2_64(v6, v7);
    V32_MM(oh0, eh1); V32_MM(oh1, eh2); V32_MM(oh2, eh3);
    V32_VEC es0 = V32_EXT(eh0, eh1, 2); V32_MM(oh0, es0);
    V32_VEC es1 = V32_EXT(eh1, eh2, 2); V32_MM(oh1, es1);
    V32_VEC es2 = V32_EXT(eh2, eh3, 2); V32_MM(oh2, es2);
    V32_VEC es3 = V32_ZIP2_64(eh3, oh3); V32_MM(oh3, es3);
    V32_VEC ev0 = V32_TRN1(oh0, es0), od0 = V32_TRN2(oh0, es0);
    V32_VEC ev1 = V32_TRN1(oh1, es1), od1 = V32_TRN2(oh1, es1);
    V32_VEC ev2 = V32_TRN1(oh2, es2), od2 = V32_TRN2(oh2, es2);
    V32_VEC ev3 = V32_TRN1(oh3, es3), od3 = V32_TRN2(oh3, es3);
    od3 = V32_SET_LANE(V32_GET_LANE(eh0, 1), od3, 3);
    V32_VEC e3_0 = V32_EXT(ev0, ev1, 2); V32_MM(od0, e3_0);
    V32_VEC e3_1 = V32_EXT(ev1, ev2, 2); V32_MM(od1, e3_1);
    V32_VEC e3_2 = V32_EXT(ev2, ev3, 2); V32_MM(od2, e3_2);
    V32_VEC e3_3 = V32_SET_LANE(V32_GET_LANE(ev3, 2), od3, 0);
    e3_3 = V32_SET_LANE(V32_GET_LANE(ev0, 1), e3_3, 3);
    V32_MM(od3, e3_3);
    V32_VEC e1_0 = V32_EXT(e3_3, e3_0, 3); V32_MM(od0, e1_0);
    V32_VEC e1_1 = V32_EXT(e3_0, e3_1, 3); V32_MM(od1, e1_1);
    V32_VEC e1_2 = V32_EXT(e3_1, e3_2, 3); V32_MM(od2, e1_2);
    V32_VEC e1_3 = V32_EXT(e3_2, e3_3, 3);
    e1_3 = V32_SET_LANE(V32_GET_LANE(od3, 2), e1_3, 2);
    e1_3 = V32_SET_LANE(V32_GET_LANE(ev0, 0), e1_3, 3);
    V32_MM(od3, e1_3);
    if (!down) {
        x[0] = V32_GET_LANE(eh0, 0);
        x[1] = V32_GET_LANE(od3, 3);
        x[2] = V32_GET_LANE(e1_3, 3);
        V32_STORE(x + 3,  V32_ZIP1(od0, e1_0)); V32_STORE(x + 7,  V32_ZIP2(od0, e1_0));
        V32_STORE(x + 11, V32_ZIP1(od1, e1_1)); V32_STORE(x + 15, V32_ZIP2(od1, e1_1));
        V32_STORE(x + 19, V32_ZIP1(od2, e1_2)); V32_STORE(x + 23, V32_ZIP2(od2, e1_2));
        V32_STORE(x + 27, V32_ZIP1(od3, e1_3)); x[31] = V32_GET_LANE(od3, 2);
    } else {
        x[0] = (V32_TY)~(uint32_t)V32_GET_LANE(eh0, 0);
        x[1] = (V32_TY)~(uint32_t)V32_GET_LANE(od3, 3);
        x[2] = (V32_TY)~(uint32_t)V32_GET_LANE(e1_3, 3);
        V32_STORE(x + 3,  V32_NOT(V32_ZIP1(od0, e1_0))); V32_STORE(x + 7,  V32_NOT(V32_ZIP2(od0, e1_0)));
        V32_STORE(x + 11, V32_NOT(V32_ZIP1(od1, e1_1))); V32_STORE(x + 15, V32_NOT(V32_ZIP2(od1, e1_1)));
        V32_STORE(x + 19, V32_NOT(V32_ZIP1(od2, e1_2))); V32_STORE(x + 23, V32_NOT(V32_ZIP2(od2, e1_2)));
        V32_STORE(x + 27, V32_NOT(V32_ZIP1(od3, e1_3))); x[31] = (V32_TY)~(uint32_t)V32_GET_LANE(od3, 2);
    }
}

TTSORT_NOINLINE static void V32_FN(sort_16to32)(V32_TY *x, long long n) {
    V32_VEC v0 = V32_LOAD(x + 0),  v1 = V32_LOAD(x + 4);
    V32_VEC v2 = V32_LOAD(x + 8),  v3 = V32_LOAD(x + 12);
    V32_VEC v4 = V32_LOAD_TAIL(x, 16, n), v5 = V32_LOAD_TAIL(x, 20, n);
    V32_VEC v6 = V32_LOAD_TAIL(x, 24, n), v7 = V32_LOAD_TAIL(x, 28, n);
    V32_MM(v0, v2); V32_MM(v1, v3); V32_MM(v4, v6); V32_MM(v5, v7);
    V32_MM(v0, v4); V32_MM(v1, v5); V32_MM(v2, v6); V32_MM(v3, v7);
    V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v4, v5); V32_MM(v6, v7);
    V32_MM(v2, v4); V32_MM(v3, v5); V32_MM(v1, v4); V32_MM(v3, v6);
    V32_MM(v1, v2); V32_MM(v3, v4); V32_MM(v5, v6);
    V32_TRANSPOSE4(v0, v1, v2, v3);
    V32_TRANSPOSE4(v4, v5, v6, v7);
    V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v0, v2); V32_MM(v1, v3);
    V32_MM(v1, v2); V32_MM(v4, v5); V32_MM(v6, v7); V32_MM(v4, v6);
    V32_MM(v5, v7); V32_MM(v5, v6); V32_MM(v2, v4); V32_MM(v3, v5);
    V32_MM(v1, v2); V32_MM(v3, v4); V32_MM(v5, v6);
    V32_VEC eh0 = V32_ZIP1_64(v0, v1), oh0 = V32_ZIP2_64(v0, v1);
    V32_VEC eh1 = V32_ZIP1_64(v2, v3), oh1 = V32_ZIP2_64(v2, v3);
    V32_VEC eh2 = V32_ZIP1_64(v4, v5), oh2 = V32_ZIP2_64(v4, v5);
    V32_VEC eh3 = V32_ZIP1_64(v6, v7), oh3 = V32_ZIP2_64(v6, v7);
    V32_MM(oh0, eh1); V32_MM(oh1, eh2); V32_MM(oh2, eh3);
    V32_VEC es0 = V32_EXT(eh0, eh1, 2); V32_MM(oh0, es0);
    V32_VEC es1 = V32_EXT(eh1, eh2, 2); V32_MM(oh1, es1);
    V32_VEC es2 = V32_EXT(eh2, eh3, 2); V32_MM(oh2, es2);
    V32_VEC es3 = V32_ZIP2_64(eh3, oh3); V32_MM(oh3, es3);
    V32_VEC ev0 = V32_TRN1(oh0, es0), od0 = V32_TRN2(oh0, es0);
    V32_VEC ev1 = V32_TRN1(oh1, es1), od1 = V32_TRN2(oh1, es1);
    V32_VEC ev2 = V32_TRN1(oh2, es2), od2 = V32_TRN2(oh2, es2);
    V32_VEC ev3 = V32_TRN1(oh3, es3), od3 = V32_TRN2(oh3, es3);
    od3 = V32_SET_LANE(V32_GET_LANE(eh0, 1), od3, 3);
    V32_VEC e3_0 = V32_EXT(ev0, ev1, 2); V32_MM(od0, e3_0);
    V32_VEC e3_1 = V32_EXT(ev1, ev2, 2); V32_MM(od1, e3_1);
    V32_VEC e3_2 = V32_EXT(ev2, ev3, 2); V32_MM(od2, e3_2);
    V32_VEC e3_3 = V32_SET_LANE(V32_GET_LANE(ev3, 2), od3, 0);
    e3_3 = V32_SET_LANE(V32_GET_LANE(ev0, 1), e3_3, 3);
    V32_MM(od3, e3_3);
    V32_VEC e1_0 = V32_EXT(e3_3, e3_0, 3); V32_MM(od0, e1_0);
    V32_VEC e1_1 = V32_EXT(e3_0, e3_1, 3); V32_MM(od1, e1_1);
    V32_VEC e1_2 = V32_EXT(e3_1, e3_2, 3); V32_MM(od2, e1_2);
    V32_VEC e1_3 = V32_EXT(e3_2, e3_3, 3);
    e1_3 = V32_SET_LANE(V32_GET_LANE(od3, 2), e1_3, 2);
    e1_3 = V32_SET_LANE(V32_GET_LANE(ev0, 0), e1_3, 3);
    V32_MM(od3, e1_3);
    V32_VEC s0 = V32_ZIP1(od0, e1_0), s1 = V32_ZIP2(od0, e1_0);
    V32_VEC s2 = V32_ZIP1(od1, e1_1), s3 = V32_ZIP2(od1, e1_1);
    V32_VEC s4 = V32_ZIP1(od2, e1_2), s5 = V32_ZIP2(od2, e1_2);
    V32_VEC s6 = V32_ZIP1(od3, e1_3);
    V32_VEC o0 = V32_SET_LANE(V32_GET_LANE(od3, 3), eh0, 1);
    o0 = V32_SET_LANE(V32_GET_LANE(e1_3, 3), o0, 2);
    o0 = V32_SET_LANE(V32_GET_LANE(s0, 0), o0, 3);
    V32_VEC o1 = V32_EXT(s0, s1, 1);
    V32_VEC o2 = V32_EXT(s1, s2, 1);
    V32_VEC o3 = V32_EXT(s2, s3, 1);
    V32_VEC o4 = V32_EXT(s3, s4, 1);
    V32_VEC o5 = V32_EXT(s4, s5, 1);
    V32_VEC o6 = V32_EXT(s5, s6, 1);
    V32_VEC o7 = V32_EXT(s6, V32_EXT(od3, od3, 2), 1);
    V32_STORE_TAIL(x, 28, n, o7);
    V32_STORE_TAIL(x, 24, n, o6);
    V32_STORE_TAIL(x, 20, n, o5);
    V32_STORE_TAIL(x, 16, n, o4);
    V32_STORE(x + 12, o3);
    V32_STORE(x + 8,  o2);
    V32_STORE(x + 4,  o1);
    V32_STORE(x + 0,  o0);
}

TTSORT_NOINLINE static void V32_FN(sort_64)(V32_TY *x, int down) {
    V32_VEC v0  = V32_LOAD(x + 0),  v1  = V32_LOAD(x + 4);
    V32_VEC v2  = V32_LOAD(x + 8),  v3  = V32_LOAD(x + 12);
    V32_VEC v4  = V32_LOAD(x + 16), v5  = V32_LOAD(x + 20);
    V32_VEC v6  = V32_LOAD(x + 24), v7  = V32_LOAD(x + 28);
    V32_VEC v8  = V32_LOAD(x + 32), v9  = V32_LOAD(x + 36);
    V32_VEC v10 = V32_LOAD(x + 40), v11 = V32_LOAD(x + 44);
    V32_VEC v12 = V32_LOAD(x + 48), v13 = V32_LOAD(x + 52);
    V32_VEC v14 = V32_LOAD(x + 56), v15 = V32_LOAD(x + 60);
    if (down) {
        v0  = V32_NOT(v0);  v1  = V32_NOT(v1);  v2  = V32_NOT(v2);  v3  = V32_NOT(v3);
        v4  = V32_NOT(v4);  v5  = V32_NOT(v5);  v6  = V32_NOT(v6);  v7  = V32_NOT(v7);
        v8  = V32_NOT(v8);  v9  = V32_NOT(v9);  v10 = V32_NOT(v10); v11 = V32_NOT(v11);
        v12 = V32_NOT(v12); v13 = V32_NOT(v13); v14 = V32_NOT(v14); v15 = V32_NOT(v15);
    }
    V32_MM(v0, v13); V32_MM(v1, v12); V32_MM(v2, v15); V32_MM(v3, v14);
    V32_MM(v4, v8);  V32_MM(v5, v6);  V32_MM(v7, v11); V32_MM(v9, v10);
    V32_MM(v0, v5);  V32_MM(v1, v7);  V32_MM(v2, v9);  V32_MM(v3, v4);
    V32_MM(v6, v13); V32_MM(v8, v14); V32_MM(v10, v15); V32_MM(v11, v12);
    V32_MM(v0, v1);  V32_MM(v2, v3);  V32_MM(v4, v5);  V32_MM(v6, v8);
    V32_MM(v7, v9);  V32_MM(v10, v11); V32_MM(v12, v13); V32_MM(v14, v15);
    V32_MM(v0, v2);  V32_MM(v1, v3);  V32_MM(v4, v10); V32_MM(v5, v11);
    V32_MM(v6, v7);  V32_MM(v8, v9);  V32_MM(v12, v14); V32_MM(v13, v15);
    V32_MM(v1, v2);  V32_MM(v3, v12); V32_MM(v4, v6);  V32_MM(v5, v7);
    V32_MM(v8, v10); V32_MM(v9, v11); V32_MM(v13, v14); V32_MM(v1, v4);
    V32_MM(v2, v6);  V32_MM(v5, v8);  V32_MM(v7, v10); V32_MM(v9, v13);
    V32_MM(v11, v14); V32_MM(v2, v4); V32_MM(v3, v6);  V32_MM(v9, v12);
    V32_MM(v11, v13); V32_MM(v3, v5); V32_MM(v6, v8);  V32_MM(v7, v9);
    V32_MM(v10, v12); V32_MM(v3, v4); V32_MM(v5, v6);  V32_MM(v7, v8);
    V32_MM(v9, v10); V32_MM(v11, v12); V32_MM(v6, v7); V32_MM(v8, v9);
    V32_TRANSPOSE4(v0, v1, v2, v3);
    V32_TRANSPOSE4(v4, v5, v6, v7);
    V32_TRANSPOSE4(v8, v9, v10, v11);
    V32_TRANSPOSE4(v12, v13, v14, v15);
    V32_MM(v0, v1);  V32_MM(v2, v3);  V32_MM(v0, v2);  V32_MM(v1, v3);
    V32_MM(v4, v5);  V32_MM(v6, v7);  V32_MM(v4, v6);  V32_MM(v5, v7);
    V32_MM(v8, v9);  V32_MM(v10, v11); V32_MM(v8, v10); V32_MM(v9, v11);
    V32_MM(v12, v13); V32_MM(v14, v15); V32_MM(v12, v14); V32_MM(v13, v15);
    V32_MM(v9, v10); V32_MM(v1, v2);  V32_MM(v13, v14); V32_MM(v3, v12);
    V32_MM(v11, v14); V32_MM(v7, v13); V32_MM(v1, v4); V32_MM(v2, v8);
    V32_MM(v5, v6);  V32_MM(v6, v9);  V32_MM(v2, v4);  V32_MM(v3, v8);
    V32_MM(v5, v12); V32_MM(v7, v12); V32_MM(v6, v8);  V32_MM(v8, v10);
    V32_MM(v3, v5);  V32_MM(v7, v9);  V32_MM(v11, v13); V32_MM(v10, v12);
    V32_MM(v3, v4);  V32_MM(v5, v6);  V32_MM(v9, v10); V32_MM(v11, v12);
    V32_MM(v7, v8);
    V32_VEC eh0 = V32_ZIP1_64(v0, v1),   oh0 = V32_ZIP2_64(v0, v1);
    V32_VEC eh1 = V32_ZIP1_64(v2, v3),   oh1 = V32_ZIP2_64(v2, v3);
    V32_VEC eh2 = V32_ZIP1_64(v4, v5),   oh2 = V32_ZIP2_64(v4, v5);
    V32_VEC eh3 = V32_ZIP1_64(v6, v7),   oh3 = V32_ZIP2_64(v6, v7);
    V32_VEC eh4 = V32_ZIP1_64(v8, v9),   oh4 = V32_ZIP2_64(v8, v9);
    V32_VEC eh5 = V32_ZIP1_64(v10, v11), oh5 = V32_ZIP2_64(v10, v11);
    V32_VEC eh6 = V32_ZIP1_64(v12, v13), oh6 = V32_ZIP2_64(v12, v13);
    V32_VEC eh7 = V32_ZIP1_64(v14, v15), oh7 = V32_ZIP2_64(v14, v15);
    V32_MM(oh0, eh1); V32_MM(oh1, eh2); V32_MM(oh2, eh3); V32_MM(oh3, eh4);
    V32_MM(oh4, eh5); V32_MM(oh5, eh6); V32_MM(oh6, eh7);
    V32_VEC es0 = V32_EXT(eh0, eh1, 2); V32_MM(oh0, es0);
    V32_VEC es1 = V32_EXT(eh1, eh2, 2); V32_MM(oh1, es1);
    V32_VEC es2 = V32_EXT(eh2, eh3, 2); V32_MM(oh2, es2);
    V32_VEC es3 = V32_EXT(eh3, eh4, 2); V32_MM(oh3, es3);
    V32_VEC es4 = V32_EXT(eh4, eh5, 2); V32_MM(oh4, es4);
    V32_VEC es5 = V32_EXT(eh5, eh6, 2); V32_MM(oh5, es5);
    V32_VEC es6 = V32_EXT(eh6, eh7, 2); V32_MM(oh6, es6);
    V32_VEC es7 = V32_ZIP2_64(eh7, oh7); V32_MM(oh7, es7);
    V32_VEC ev0 = V32_TRN1(oh0, es0), od0 = V32_TRN2(oh0, es0);
    V32_VEC ev1 = V32_TRN1(oh1, es1), od1 = V32_TRN2(oh1, es1);
    V32_VEC ev2 = V32_TRN1(oh2, es2), od2 = V32_TRN2(oh2, es2);
    V32_VEC ev3 = V32_TRN1(oh3, es3), od3 = V32_TRN2(oh3, es3);
    V32_VEC ev4 = V32_TRN1(oh4, es4), od4 = V32_TRN2(oh4, es4);
    V32_VEC ev5 = V32_TRN1(oh5, es5), od5 = V32_TRN2(oh5, es5);
    V32_VEC ev6 = V32_TRN1(oh6, es6), od6 = V32_TRN2(oh6, es6);
    V32_VEC ev7 = V32_TRN1(oh7, es7), od7 = V32_TRN2(oh7, es7);
    od7 = V32_SET_LANE(V32_GET_LANE(eh0, 1), od7, 3);
    V32_VEC e3_0 = V32_EXT(ev0, ev1, 2); V32_MM(od0, e3_0);
    V32_VEC e3_1 = V32_EXT(ev1, ev2, 2); V32_MM(od1, e3_1);
    V32_VEC e3_2 = V32_EXT(ev2, ev3, 2); V32_MM(od2, e3_2);
    V32_VEC e3_3 = V32_EXT(ev3, ev4, 2); V32_MM(od3, e3_3);
    V32_VEC e3_4 = V32_EXT(ev4, ev5, 2); V32_MM(od4, e3_4);
    V32_VEC e3_5 = V32_EXT(ev5, ev6, 2); V32_MM(od5, e3_5);
    V32_VEC e3_6 = V32_EXT(ev6, ev7, 2); V32_MM(od6, e3_6);
    V32_VEC e3_7 = V32_SET_LANE(V32_GET_LANE(ev7, 2), od7, 0);
    e3_7 = V32_SET_LANE(V32_GET_LANE(ev0, 1), e3_7, 3);
    V32_MM(od7, e3_7);
    V32_VEC e1_0 = V32_EXT(e3_7, e3_0, 3); V32_MM(od0, e1_0);
    V32_VEC e1_1 = V32_EXT(e3_0, e3_1, 3); V32_MM(od1, e1_1);
    V32_VEC e1_2 = V32_EXT(e3_1, e3_2, 3); V32_MM(od2, e1_2);
    V32_VEC e1_3 = V32_EXT(e3_2, e3_3, 3); V32_MM(od3, e1_3);
    V32_VEC e1_4 = V32_EXT(e3_3, e3_4, 3); V32_MM(od4, e1_4);
    V32_VEC e1_5 = V32_EXT(e3_4, e3_5, 3); V32_MM(od5, e1_5);
    V32_VEC e1_6 = V32_EXT(e3_5, e3_6, 3); V32_MM(od6, e1_6);
    V32_VEC e1_7 = V32_EXT(e3_6, e3_7, 3);
    e1_7 = V32_SET_LANE(V32_GET_LANE(od7, 2), e1_7, 2);
    e1_7 = V32_SET_LANE(V32_GET_LANE(ev0, 0), e1_7, 3);
    V32_MM(od7, e1_7);
    if (!down) {
        x[0] = V32_GET_LANE(eh0, 0);
        x[1] = V32_GET_LANE(od7, 3);
        x[2] = V32_GET_LANE(e1_7, 3);
        V32_STORE(x + 3,  V32_ZIP1(od0, e1_0)); V32_STORE(x + 7,  V32_ZIP2(od0, e1_0));
        V32_STORE(x + 11, V32_ZIP1(od1, e1_1)); V32_STORE(x + 15, V32_ZIP2(od1, e1_1));
        V32_STORE(x + 19, V32_ZIP1(od2, e1_2)); V32_STORE(x + 23, V32_ZIP2(od2, e1_2));
        V32_STORE(x + 27, V32_ZIP1(od3, e1_3)); V32_STORE(x + 31, V32_ZIP2(od3, e1_3));
        V32_STORE(x + 35, V32_ZIP1(od4, e1_4)); V32_STORE(x + 39, V32_ZIP2(od4, e1_4));
        V32_STORE(x + 43, V32_ZIP1(od5, e1_5)); V32_STORE(x + 47, V32_ZIP2(od5, e1_5));
        V32_STORE(x + 51, V32_ZIP1(od6, e1_6)); V32_STORE(x + 55, V32_ZIP2(od6, e1_6));
        V32_STORE(x + 59, V32_ZIP1(od7, e1_7)); x[63] = V32_GET_LANE(od7, 2);
    } else {
        x[0] = (V32_TY)~(uint32_t)V32_GET_LANE(eh0, 0);
        x[1] = (V32_TY)~(uint32_t)V32_GET_LANE(od7, 3);
        x[2] = (V32_TY)~(uint32_t)V32_GET_LANE(e1_7, 3);
        V32_STORE(x + 3,  V32_NOT(V32_ZIP1(od0, e1_0))); V32_STORE(x + 7,  V32_NOT(V32_ZIP2(od0, e1_0)));
        V32_STORE(x + 11, V32_NOT(V32_ZIP1(od1, e1_1))); V32_STORE(x + 15, V32_NOT(V32_ZIP2(od1, e1_1)));
        V32_STORE(x + 19, V32_NOT(V32_ZIP1(od2, e1_2))); V32_STORE(x + 23, V32_NOT(V32_ZIP2(od2, e1_2)));
        V32_STORE(x + 27, V32_NOT(V32_ZIP1(od3, e1_3))); V32_STORE(x + 31, V32_NOT(V32_ZIP2(od3, e1_3)));
        V32_STORE(x + 35, V32_NOT(V32_ZIP1(od4, e1_4))); V32_STORE(x + 39, V32_NOT(V32_ZIP2(od4, e1_4)));
        V32_STORE(x + 43, V32_NOT(V32_ZIP1(od5, e1_5))); V32_STORE(x + 47, V32_NOT(V32_ZIP2(od5, e1_5)));
        V32_STORE(x + 51, V32_NOT(V32_ZIP1(od6, e1_6))); V32_STORE(x + 55, V32_NOT(V32_ZIP2(od6, e1_6)));
        V32_STORE(x + 59, V32_NOT(V32_ZIP1(od7, e1_7))); x[63] = (V32_TY)~(uint32_t)V32_GET_LANE(od7, 2);
    }
}

TTSORT_NOINLINE static void V32_FN(sort_32to64)(V32_TY *x, long long n) {
    V32_VEC v0  = V32_LOAD(x + 0),  v1  = V32_LOAD(x + 4);
    V32_VEC v2  = V32_LOAD(x + 8),  v3  = V32_LOAD(x + 12);
    V32_VEC v4  = V32_LOAD(x + 16), v5  = V32_LOAD(x + 20);
    V32_VEC v6  = V32_LOAD(x + 24), v7  = V32_LOAD(x + 28);
    V32_VEC v8  = V32_LOAD_TAIL(x, 32, n), v9  = V32_LOAD_TAIL(x, 36, n);
    V32_VEC v10 = V32_LOAD_TAIL(x, 40, n), v11 = V32_LOAD_TAIL(x, 44, n);
    V32_VEC v12 = V32_LOAD_TAIL(x, 48, n), v13 = V32_LOAD_TAIL(x, 52, n);
    V32_VEC v14 = V32_LOAD_TAIL(x, 56, n), v15 = V32_LOAD_TAIL(x, 60, n);
    V32_MM(v0, v13); V32_MM(v1, v12); V32_MM(v2, v15); V32_MM(v3, v14);
    V32_MM(v4, v8);  V32_MM(v5, v6);  V32_MM(v7, v11); V32_MM(v9, v10);
    V32_MM(v0, v5);  V32_MM(v1, v7);  V32_MM(v2, v9);  V32_MM(v3, v4);
    V32_MM(v6, v13); V32_MM(v8, v14); V32_MM(v10, v15); V32_MM(v11, v12);
    V32_MM(v0, v1);  V32_MM(v2, v3);  V32_MM(v4, v5);  V32_MM(v6, v8);
    V32_MM(v7, v9);  V32_MM(v10, v11); V32_MM(v12, v13); V32_MM(v14, v15);
    V32_MM(v0, v2);  V32_MM(v1, v3);  V32_MM(v4, v10); V32_MM(v5, v11);
    V32_MM(v6, v7);  V32_MM(v8, v9);  V32_MM(v12, v14); V32_MM(v13, v15);
    V32_MM(v1, v2);  V32_MM(v3, v12); V32_MM(v4, v6);  V32_MM(v5, v7);
    V32_MM(v8, v10); V32_MM(v9, v11); V32_MM(v13, v14); V32_MM(v1, v4);
    V32_MM(v2, v6);  V32_MM(v5, v8);  V32_MM(v7, v10); V32_MM(v9, v13);
    V32_MM(v11, v14); V32_MM(v2, v4); V32_MM(v3, v6);  V32_MM(v9, v12);
    V32_MM(v11, v13); V32_MM(v3, v5); V32_MM(v6, v8);  V32_MM(v7, v9);
    V32_MM(v10, v12); V32_MM(v3, v4); V32_MM(v5, v6);  V32_MM(v7, v8);
    V32_MM(v9, v10); V32_MM(v11, v12); V32_MM(v6, v7); V32_MM(v8, v9);
    V32_TRANSPOSE4(v0, v1, v2, v3);
    V32_TRANSPOSE4(v4, v5, v6, v7);
    V32_TRANSPOSE4(v8, v9, v10, v11);
    V32_TRANSPOSE4(v12, v13, v14, v15);
    V32_MM(v0, v1);  V32_MM(v2, v3);  V32_MM(v0, v2);  V32_MM(v1, v3);
    V32_MM(v4, v5);  V32_MM(v6, v7);  V32_MM(v4, v6);  V32_MM(v5, v7);
    V32_MM(v8, v9);  V32_MM(v10, v11); V32_MM(v8, v10); V32_MM(v9, v11);
    V32_MM(v12, v13); V32_MM(v14, v15); V32_MM(v12, v14); V32_MM(v13, v15);
    V32_MM(v9, v10); V32_MM(v1, v2);  V32_MM(v13, v14); V32_MM(v3, v12);
    V32_MM(v11, v14); V32_MM(v7, v13); V32_MM(v1, v4); V32_MM(v2, v8);
    V32_MM(v5, v6);  V32_MM(v6, v9);  V32_MM(v2, v4);  V32_MM(v3, v8);
    V32_MM(v5, v12); V32_MM(v7, v12); V32_MM(v6, v8);  V32_MM(v8, v10);
    V32_MM(v3, v5);  V32_MM(v7, v9);  V32_MM(v11, v13); V32_MM(v10, v12);
    V32_MM(v3, v4);  V32_MM(v5, v6);  V32_MM(v9, v10); V32_MM(v11, v12);
    V32_MM(v7, v8);
    V32_VEC eh0 = V32_ZIP1_64(v0, v1),   oh0 = V32_ZIP2_64(v0, v1);
    V32_VEC eh1 = V32_ZIP1_64(v2, v3),   oh1 = V32_ZIP2_64(v2, v3);
    V32_VEC eh2 = V32_ZIP1_64(v4, v5),   oh2 = V32_ZIP2_64(v4, v5);
    V32_VEC eh3 = V32_ZIP1_64(v6, v7),   oh3 = V32_ZIP2_64(v6, v7);
    V32_VEC eh4 = V32_ZIP1_64(v8, v9),   oh4 = V32_ZIP2_64(v8, v9);
    V32_VEC eh5 = V32_ZIP1_64(v10, v11), oh5 = V32_ZIP2_64(v10, v11);
    V32_VEC eh6 = V32_ZIP1_64(v12, v13), oh6 = V32_ZIP2_64(v12, v13);
    V32_VEC eh7 = V32_ZIP1_64(v14, v15), oh7 = V32_ZIP2_64(v14, v15);
    V32_MM(oh0, eh1); V32_MM(oh1, eh2); V32_MM(oh2, eh3); V32_MM(oh3, eh4);
    V32_MM(oh4, eh5); V32_MM(oh5, eh6); V32_MM(oh6, eh7);
    V32_VEC es0 = V32_EXT(eh0, eh1, 2); V32_MM(oh0, es0);
    V32_VEC es1 = V32_EXT(eh1, eh2, 2); V32_MM(oh1, es1);
    V32_VEC es2 = V32_EXT(eh2, eh3, 2); V32_MM(oh2, es2);
    V32_VEC es3 = V32_EXT(eh3, eh4, 2); V32_MM(oh3, es3);
    V32_VEC es4 = V32_EXT(eh4, eh5, 2); V32_MM(oh4, es4);
    V32_VEC es5 = V32_EXT(eh5, eh6, 2); V32_MM(oh5, es5);
    V32_VEC es6 = V32_EXT(eh6, eh7, 2); V32_MM(oh6, es6);
    V32_VEC es7 = V32_ZIP2_64(eh7, oh7); V32_MM(oh7, es7);
    V32_VEC ev0 = V32_TRN1(oh0, es0), od0 = V32_TRN2(oh0, es0);
    V32_VEC ev1 = V32_TRN1(oh1, es1), od1 = V32_TRN2(oh1, es1);
    V32_VEC ev2 = V32_TRN1(oh2, es2), od2 = V32_TRN2(oh2, es2);
    V32_VEC ev3 = V32_TRN1(oh3, es3), od3 = V32_TRN2(oh3, es3);
    V32_VEC ev4 = V32_TRN1(oh4, es4), od4 = V32_TRN2(oh4, es4);
    V32_VEC ev5 = V32_TRN1(oh5, es5), od5 = V32_TRN2(oh5, es5);
    V32_VEC ev6 = V32_TRN1(oh6, es6), od6 = V32_TRN2(oh6, es6);
    V32_VEC ev7 = V32_TRN1(oh7, es7), od7 = V32_TRN2(oh7, es7);
    od7 = V32_SET_LANE(V32_GET_LANE(eh0, 1), od7, 3);
    V32_VEC e3_0 = V32_EXT(ev0, ev1, 2); V32_MM(od0, e3_0);
    V32_VEC e3_1 = V32_EXT(ev1, ev2, 2); V32_MM(od1, e3_1);
    V32_VEC e3_2 = V32_EXT(ev2, ev3, 2); V32_MM(od2, e3_2);
    V32_VEC e3_3 = V32_EXT(ev3, ev4, 2); V32_MM(od3, e3_3);
    V32_VEC e3_4 = V32_EXT(ev4, ev5, 2); V32_MM(od4, e3_4);
    V32_VEC e3_5 = V32_EXT(ev5, ev6, 2); V32_MM(od5, e3_5);
    V32_VEC e3_6 = V32_EXT(ev6, ev7, 2); V32_MM(od6, e3_6);
    V32_VEC e3_7 = V32_SET_LANE(V32_GET_LANE(ev7, 2), od7, 0);
    e3_7 = V32_SET_LANE(V32_GET_LANE(ev0, 1), e3_7, 3);
    V32_MM(od7, e3_7);
    V32_VEC e1_0 = V32_EXT(e3_7, e3_0, 3); V32_MM(od0, e1_0);
    V32_VEC e1_1 = V32_EXT(e3_0, e3_1, 3); V32_MM(od1, e1_1);
    V32_VEC e1_2 = V32_EXT(e3_1, e3_2, 3); V32_MM(od2, e1_2);
    V32_VEC e1_3 = V32_EXT(e3_2, e3_3, 3); V32_MM(od3, e1_3);
    V32_VEC e1_4 = V32_EXT(e3_3, e3_4, 3); V32_MM(od4, e1_4);
    V32_VEC e1_5 = V32_EXT(e3_4, e3_5, 3); V32_MM(od5, e1_5);
    V32_VEC e1_6 = V32_EXT(e3_5, e3_6, 3); V32_MM(od6, e1_6);
    V32_VEC e1_7 = V32_EXT(e3_6, e3_7, 3);
    e1_7 = V32_SET_LANE(V32_GET_LANE(od7, 2), e1_7, 2);
    e1_7 = V32_SET_LANE(V32_GET_LANE(ev0, 0), e1_7, 3);
    V32_MM(od7, e1_7);
    V32_VEC s0  = V32_ZIP1(od0, e1_0), s1  = V32_ZIP2(od0, e1_0);
    V32_VEC s2  = V32_ZIP1(od1, e1_1), s3  = V32_ZIP2(od1, e1_1);
    V32_VEC s4  = V32_ZIP1(od2, e1_2), s5  = V32_ZIP2(od2, e1_2);
    V32_VEC s6  = V32_ZIP1(od3, e1_3), s7  = V32_ZIP2(od3, e1_3);
    V32_VEC s8  = V32_ZIP1(od4, e1_4), s9  = V32_ZIP2(od4, e1_4);
    V32_VEC s10 = V32_ZIP1(od5, e1_5), s11 = V32_ZIP2(od5, e1_5);
    V32_VEC s12 = V32_ZIP1(od6, e1_6), s13 = V32_ZIP2(od6, e1_6);
    V32_VEC s14 = V32_ZIP1(od7, e1_7);
    V32_VEC o0 = V32_SET_LANE(V32_GET_LANE(od7, 3), eh0, 1);
    o0 = V32_SET_LANE(V32_GET_LANE(e1_7, 3), o0, 2);
    o0 = V32_SET_LANE(V32_GET_LANE(s0, 0), o0, 3);
    V32_VEC o1  = V32_EXT(s0,  s1,  1);
    V32_VEC o2  = V32_EXT(s1,  s2,  1);
    V32_VEC o3  = V32_EXT(s2,  s3,  1);
    V32_VEC o4  = V32_EXT(s3,  s4,  1);
    V32_VEC o5  = V32_EXT(s4,  s5,  1);
    V32_VEC o6  = V32_EXT(s5,  s6,  1);
    V32_VEC o7  = V32_EXT(s6,  s7,  1);
    V32_VEC o8  = V32_EXT(s7,  s8,  1);
    V32_VEC o9  = V32_EXT(s8,  s9,  1);
    V32_VEC o10 = V32_EXT(s9,  s10, 1);
    V32_VEC o11 = V32_EXT(s10, s11, 1);
    V32_VEC o12 = V32_EXT(s11, s12, 1);
    V32_VEC o13 = V32_EXT(s12, s13, 1);
    V32_VEC o14 = V32_EXT(s13, s14, 1);
    V32_VEC o15 = V32_EXT(s14, V32_EXT(od7, od7, 2), 1);
    V32_STORE_TAIL(x, 60, n, o15);
    V32_STORE_TAIL(x, 56, n, o14);
    V32_STORE_TAIL(x, 52, n, o13);
    V32_STORE_TAIL(x, 48, n, o12);
    V32_STORE_TAIL(x, 44, n, o11);
    V32_STORE_TAIL(x, 40, n, o10);
    V32_STORE_TAIL(x, 36, n, o9);
    V32_STORE_TAIL(x, 32, n, o8);
    V32_STORE(x + 28, o7);
    V32_STORE(x + 24, o6);
    V32_STORE(x + 20, o5);
    V32_STORE(x + 16, o4);
    V32_STORE(x + 12, o3);
    V32_STORE(x + 8,  o2);
    V32_STORE(x + 4,  o1);
    V32_STORE(x + 0,  o0);
}
#endif /* V32_REGS_32 */

TTSORT_NOINLINE static void V32_FN(V_8)(V32_TY *x, int down) {
    V32_VEC v0 = V32_LOAD(x), v1 = V32_LOAD(x + 4);
    if (!down) { V32_MM(v0, v1); V32_V_FINISH_PAIR(v0, v1, 0); }
    else       { V32_MM(v1, v0); V32_V_FINISH_PAIR(v0, v1, 1); }
    V32_STORE(x, v0); V32_STORE(x + 4, v1);
}

TTSORT_NOINLINE static void V32_FN(V_16)(V32_TY *x, int down) {
    V32_VEC v0 = V32_LOAD(x + 0), v1 = V32_LOAD(x + 4);
    V32_VEC v2 = V32_LOAD(x + 8), v3 = V32_LOAD(x + 12);
    if (!down) {
        V32_MM(v0, v2); V32_MM(v1, v3);
        V32_MM(v0, v1); V32_MM(v2, v3);
        V32_FINISH4_STORE(x, v0, v1, v2, v3, 0);
    } else {
        V32_MM(v2, v0); V32_MM(v3, v1);
        V32_MM(v1, v0); V32_MM(v3, v2);
        V32_FINISH4_STORE(x, v0, v1, v2, v3, 1);
    }
}

TTSORT_NOINLINE static void V32_FN(V_8to16)(V32_TY *x, long long n) {
    V32_VEC v0 = V32_LOAD(x + 0), v1 = V32_LOAD(x + 4);
    V32_VEC v2 = V32_LOAD_TAIL(x, 8, n), v3 = V32_LOAD_TAIL(x, 12, n);
    V32_MM(v0, v2); V32_MM(v1, v3);
    V32_MM(v0, v1); V32_MM(v2, v3);
    V32_V_FINISH_PAIR(v0, v1, 0);
    V32_V_FINISH_PAIR(v2, v3, 0);
    V32_STORE_TAIL(x, 12, n, v3);
    V32_STORE_TAIL(x, 8,  n, v2);
    V32_STORE(x + 4, v1);
    V32_STORE(x + 0, v0);
}

TTSORT_NOINLINE static void V32_FN(V_32)(V32_TY *x, int down) {
    V32_VEC v0 = V32_LOAD(x + 0),  v1 = V32_LOAD(x + 4);
    V32_VEC v2 = V32_LOAD(x + 8),  v3 = V32_LOAD(x + 12);
    V32_VEC v4 = V32_LOAD(x + 16), v5 = V32_LOAD(x + 20);
    V32_VEC v6 = V32_LOAD(x + 24), v7 = V32_LOAD(x + 28);
    if (!down) {
        V32_MM(v0, v4); V32_MM(v1, v5); V32_MM(v2, v6); V32_MM(v3, v7);
        V32_MM(v0, v2); V32_MM(v1, v3); V32_MM(v4, v6); V32_MM(v5, v7);
        V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v4, v5); V32_MM(v6, v7);
        V32_FINISH4_STORE(x + 0,  v0, v1, v2, v3, 0);
        V32_FINISH4_STORE(x + 16, v4, v5, v6, v7, 0);
    } else {
        V32_MM(v4, v0); V32_MM(v5, v1); V32_MM(v6, v2); V32_MM(v7, v3);
        V32_MM(v2, v0); V32_MM(v3, v1); V32_MM(v6, v4); V32_MM(v7, v5);
        V32_MM(v1, v0); V32_MM(v3, v2); V32_MM(v5, v4); V32_MM(v7, v6);
        V32_FINISH4_STORE(x + 0,  v0, v1, v2, v3, 1);
        V32_FINISH4_STORE(x + 16, v4, v5, v6, v7, 1);
    }
}

TTSORT_NOINLINE static void V32_FN(V_16to32)(V32_TY *x, long long n) {
    V32_VEC v0 = V32_LOAD(x + 0),  v1 = V32_LOAD(x + 4);
    V32_VEC v2 = V32_LOAD(x + 8),  v3 = V32_LOAD(x + 12);
    V32_VEC v4 = V32_LOAD_TAIL(x, 16, n), v5 = V32_LOAD_TAIL(x, 20, n);
    V32_VEC v6 = V32_LOAD_TAIL(x, 24, n), v7 = V32_LOAD_TAIL(x, 28, n);
    V32_MM(v0, v4); V32_MM(v1, v5); V32_MM(v2, v6); V32_MM(v3, v7);
    V32_MM(v0, v2); V32_MM(v1, v3); V32_MM(v4, v6); V32_MM(v5, v7);
    V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v4, v5); V32_MM(v6, v7);
    V32_V_FINISH_PAIR(v0, v1, 0); V32_V_FINISH_PAIR(v2, v3, 0);
    V32_V_FINISH_PAIR(v4, v5, 0); V32_V_FINISH_PAIR(v6, v7, 0);
    V32_STORE_TAIL(x, 28, n, v7);
    V32_STORE_TAIL(x, 24, n, v6);
    V32_STORE_TAIL(x, 20, n, v5);
    V32_STORE_TAIL(x, 16, n, v4);
    V32_STORE(x + 12, v3);
    V32_STORE(x + 8,  v2);
    V32_STORE(x + 4,  v1);
    V32_STORE(x + 0,  v0);
}

#ifdef V32_REGS_32
#define V32_V64_BODY(p, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15, down) do { \
    if (!(down)) { \
        V32_MM(v0, v8);  V32_MM(v1, v9);  V32_MM(v2, v10); V32_MM(v3, v11); \
        V32_MM(v4, v12); V32_MM(v5, v13); V32_MM(v6, v14); V32_MM(v7, v15); \
        V32_MM(v0, v4);  V32_MM(v1, v5);  V32_MM(v2, v6);  V32_MM(v3, v7); \
        V32_MM(v8, v12); V32_MM(v9, v13); V32_MM(v10, v14); V32_MM(v11, v15); \
        V32_MM(v0, v2);  V32_MM(v1, v3);  V32_MM(v4, v6);  V32_MM(v5, v7); \
        V32_MM(v8, v10); V32_MM(v9, v11); V32_MM(v12, v14); V32_MM(v13, v15); \
        V32_MM(v0, v1);  V32_MM(v2, v3);  V32_MM(v4, v5);  V32_MM(v6, v7); \
        V32_MM(v8, v9);  V32_MM(v10, v11); V32_MM(v12, v13); V32_MM(v14, v15); \
        V32_FINISH4_STORE((p) + 0,  v0,  v1,  v2,  v3,  0); V32_BARRIER(); \
        V32_FINISH4_STORE((p) + 16, v4,  v5,  v6,  v7,  0); V32_BARRIER(); \
        V32_FINISH4_STORE((p) + 32, v8,  v9,  v10, v11, 0); V32_BARRIER(); \
        V32_FINISH4_STORE((p) + 48, v12, v13, v14, v15, 0); \
    } else { \
        V32_MM(v8, v0);  V32_MM(v9, v1);  V32_MM(v10, v2); V32_MM(v11, v3); \
        V32_MM(v12, v4); V32_MM(v13, v5); V32_MM(v14, v6); V32_MM(v15, v7); \
        V32_MM(v4, v0);  V32_MM(v5, v1);  V32_MM(v6, v2);  V32_MM(v7, v3); \
        V32_MM(v12, v8); V32_MM(v13, v9); V32_MM(v14, v10); V32_MM(v15, v11); \
        V32_MM(v2, v0);  V32_MM(v3, v1);  V32_MM(v6, v4);  V32_MM(v7, v5); \
        V32_MM(v10, v8); V32_MM(v11, v9); V32_MM(v14, v12); V32_MM(v15, v13); \
        V32_MM(v1, v0);  V32_MM(v3, v2);  V32_MM(v5, v4);  V32_MM(v7, v6); \
        V32_MM(v9, v8);  V32_MM(v11, v10); V32_MM(v13, v12); V32_MM(v15, v14); \
        V32_FINISH4_STORE((p) + 0,  v0,  v1,  v2,  v3,  1); V32_BARRIER(); \
        V32_FINISH4_STORE((p) + 16, v4,  v5,  v6,  v7,  1); V32_BARRIER(); \
        V32_FINISH4_STORE((p) + 32, v8,  v9,  v10, v11, 1); V32_BARRIER(); \
        V32_FINISH4_STORE((p) + 48, v12, v13, v14, v15, 1); \
    } \
} while (0)

TTSORT_NOINLINE static void V32_FN(V_64)(V32_TY *x, int down) {
    V32_VEC v0  = V32_LOAD(x + 0),  v1  = V32_LOAD(x + 4);
    V32_VEC v2  = V32_LOAD(x + 8),  v3  = V32_LOAD(x + 12);
    V32_VEC v4  = V32_LOAD(x + 16), v5  = V32_LOAD(x + 20);
    V32_VEC v6  = V32_LOAD(x + 24), v7  = V32_LOAD(x + 28);
    V32_VEC v8  = V32_LOAD(x + 32), v9  = V32_LOAD(x + 36);
    V32_VEC v10 = V32_LOAD(x + 40), v11 = V32_LOAD(x + 44);
    V32_VEC v12 = V32_LOAD(x + 48), v13 = V32_LOAD(x + 52);
    V32_VEC v14 = V32_LOAD(x + 56), v15 = V32_LOAD(x + 60);
    if (!down) { V32_V64_BODY(x, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15, 0); }
    else       { V32_V64_BODY(x, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15, 1); }
}

#define V32_V128_PHASE(x, down) do { \
    V32_VEC v0 = V32_LOAD((x) + 0),   t = V32_LOAD((x) + 64); \
    if (!(down)) V32_MM(v0, t); else V32_MM(t, v0); V32_STORE((x) + 64, t); \
    V32_VEC v1 = V32_LOAD((x) + 4);   t = V32_LOAD((x) + 68); \
    if (!(down)) V32_MM(v1, t); else V32_MM(t, v1); V32_STORE((x) + 68, t); V32_BARRIER(); \
    V32_VEC v2 = V32_LOAD((x) + 8);   t = V32_LOAD((x) + 72); \
    if (!(down)) V32_MM(v2, t); else V32_MM(t, v2); V32_STORE((x) + 72, t); \
    V32_VEC v3 = V32_LOAD((x) + 12);  t = V32_LOAD((x) + 76); \
    if (!(down)) V32_MM(v3, t); else V32_MM(t, v3); V32_STORE((x) + 76, t); V32_BARRIER(); \
    V32_VEC v4 = V32_LOAD((x) + 16);  t = V32_LOAD((x) + 80); \
    if (!(down)) V32_MM(v4, t); else V32_MM(t, v4); V32_STORE((x) + 80, t); \
    V32_VEC v5 = V32_LOAD((x) + 20);  t = V32_LOAD((x) + 84); \
    if (!(down)) V32_MM(v5, t); else V32_MM(t, v5); V32_STORE((x) + 84, t); V32_BARRIER(); \
    V32_VEC v6 = V32_LOAD((x) + 24);  t = V32_LOAD((x) + 88); \
    if (!(down)) V32_MM(v6, t); else V32_MM(t, v6); V32_STORE((x) + 88, t); \
    V32_VEC v7 = V32_LOAD((x) + 28);  t = V32_LOAD((x) + 92); \
    if (!(down)) V32_MM(v7, t); else V32_MM(t, v7); V32_STORE((x) + 92, t); V32_BARRIER(); \
    V32_VEC v8 = V32_LOAD((x) + 32);  t = V32_LOAD((x) + 96); \
    if (!(down)) V32_MM(v8, t); else V32_MM(t, v8); V32_STORE((x) + 96, t); \
    V32_VEC v9 = V32_LOAD((x) + 36);  t = V32_LOAD((x) + 100); \
    if (!(down)) V32_MM(v9, t); else V32_MM(t, v9); V32_STORE((x) + 100, t); V32_BARRIER(); \
    V32_VEC v10 = V32_LOAD((x) + 40); t = V32_LOAD((x) + 104); \
    if (!(down)) V32_MM(v10, t); else V32_MM(t, v10); V32_STORE((x) + 104, t); \
    V32_VEC v11 = V32_LOAD((x) + 44); t = V32_LOAD((x) + 108); \
    if (!(down)) V32_MM(v11, t); else V32_MM(t, v11); V32_STORE((x) + 108, t); V32_BARRIER(); \
    V32_VEC v12 = V32_LOAD((x) + 48); t = V32_LOAD((x) + 112); \
    if (!(down)) V32_MM(v12, t); else V32_MM(t, v12); V32_STORE((x) + 112, t); \
    V32_VEC v13 = V32_LOAD((x) + 52); t = V32_LOAD((x) + 116); \
    if (!(down)) V32_MM(v13, t); else V32_MM(t, v13); V32_STORE((x) + 116, t); V32_BARRIER(); \
    V32_VEC v14 = V32_LOAD((x) + 56); t = V32_LOAD((x) + 120); \
    if (!(down)) V32_MM(v14, t); else V32_MM(t, v14); V32_STORE((x) + 120, t); \
    V32_VEC v15 = V32_LOAD((x) + 60); t = V32_LOAD((x) + 124); \
    if (!(down)) V32_MM(v15, t); else V32_MM(t, v15); V32_STORE((x) + 124, t); \
    V32_BARRIER(); \
    V32_V64_BODY((x), v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15, (down)); \
} while (0)

/* Fused 17-register zero-spill V_128 for 32-reg NEON (1.5 passes vs 2.0 + 9 calls). */
TTSORT_NOINLINE static void V32_FN(V_128)(V32_TY *x, int down) {
    if (!down) { V32_V128_PHASE(x, 0); }
    else       { V32_V128_PHASE(x, 1); }
    V32_FN(V_64)(x + 64, down);
}
#undef V32_V128_PHASE

#define V32_M96_PHASE(x, down) do { \
    V32_VEC a0 = V32_LOAD((x) + 0),  b0 = V32_LOAD((x) + 64); \
    V32_VEC a1 = V32_LOAD((x) + 4),  b1 = V32_LOAD((x) + 68); \
    V32_VEC a2 = V32_LOAD((x) + 8),  b2 = V32_LOAD((x) + 72); \
    V32_VEC a3 = V32_LOAD((x) + 12), b3 = V32_LOAD((x) + 76); \
    V32_VEC a4 = V32_LOAD((x) + 16), b4 = V32_LOAD((x) + 80); \
    V32_VEC a5 = V32_LOAD((x) + 20), b5 = V32_LOAD((x) + 84); \
    V32_VEC a6 = V32_LOAD((x) + 24), b6 = V32_LOAD((x) + 88); \
    V32_VEC a7 = V32_LOAD((x) + 28), b7 = V32_LOAD((x) + 92); \
    if (!(down)) { \
        V32_MM(a0, b0); V32_MM(a1, b1); V32_MM(a2, b2); V32_MM(a3, b3); \
        V32_MM(a4, b4); V32_MM(a5, b5); V32_MM(a6, b6); V32_MM(a7, b7); \
        V32_MM(b0, b4); V32_MM(b1, b5); V32_MM(b2, b6); V32_MM(b3, b7); \
        V32_MM(b0, b2); V32_MM(b1, b3); V32_MM(b4, b6); V32_MM(b5, b7); \
        V32_MM(b0, b1); V32_MM(b2, b3); V32_MM(b4, b5); V32_MM(b6, b7); \
        V32_FINISH4_STORE((x) + 64, b0, b1, b2, b3, 0); \
        V32_FINISH4_STORE((x) + 80, b4, b5, b6, b7, 0); \
    } else { \
        V32_MM(b0, a0); V32_MM(b1, a1); V32_MM(b2, a2); V32_MM(b3, a3); \
        V32_MM(b4, a4); V32_MM(b5, a5); V32_MM(b6, a6); V32_MM(b7, a7); \
        V32_MM(b4, b0); V32_MM(b5, b1); V32_MM(b6, b2); V32_MM(b7, b3); \
        V32_MM(b2, b0); V32_MM(b3, b1); V32_MM(b6, b4); V32_MM(b7, b5); \
        V32_MM(b1, b0); V32_MM(b3, b2); V32_MM(b5, b4); V32_MM(b7, b6); \
        V32_FINISH4_STORE((x) + 64, b0, b1, b2, b3, 1); \
        V32_FINISH4_STORE((x) + 80, b4, b5, b6, b7, 1); \
    } \
    V32_BARRIER(); \
    b0 = V32_LOAD((x) + 32); b1 = V32_LOAD((x) + 36); \
    b2 = V32_LOAD((x) + 40); b3 = V32_LOAD((x) + 44); \
    b4 = V32_LOAD((x) + 48); b5 = V32_LOAD((x) + 52); \
    b6 = V32_LOAD((x) + 56); b7 = V32_LOAD((x) + 60); \
    V32_V64_BODY((x), a0,a1,a2,a3,a4,a5,a6,a7,b0,b1,b2,b3,b4,b5,b6,b7, (down)); \
} while (0)

/* Zero-stack 16-register N=96 (3*32) sort for 32-reg NEON (1-pass fused merge). */
TTSORT_NOINLINE static void V32_FN(sort_96)(V32_TY *x, int down) {
    V32_FN(sort_64)(x, !down);
    V32_FN(sort_32)(x + 64, down);
    if (!down) { V32_M96_PHASE(x, 0); }
    else       { V32_M96_PHASE(x, 1); }
}
#undef V32_M96_PHASE
#undef V32_V64_BODY

TTSORT_NOINLINE static void V32_FN(V_32to64)(V32_TY *x, long long n) {
    V32_VEC v0  = V32_LOAD(x + 0),  v1  = V32_LOAD(x + 4);
    V32_VEC v2  = V32_LOAD(x + 8),  v3  = V32_LOAD(x + 12);
    V32_VEC v4  = V32_LOAD(x + 16), v5  = V32_LOAD(x + 20);
    V32_VEC v6  = V32_LOAD(x + 24), v7  = V32_LOAD(x + 28);
    V32_VEC v8  = V32_LOAD_TAIL(x, 32, n), v9  = V32_LOAD_TAIL(x, 36, n);
    V32_VEC v10 = V32_LOAD_TAIL(x, 40, n), v11 = V32_LOAD_TAIL(x, 44, n);
    V32_VEC v12 = V32_LOAD_TAIL(x, 48, n), v13 = V32_LOAD_TAIL(x, 52, n);
    V32_VEC v14 = V32_LOAD_TAIL(x, 56, n), v15 = V32_LOAD_TAIL(x, 60, n);
    V32_MM(v0, v8);  V32_MM(v1, v9);  V32_MM(v2, v10); V32_MM(v3, v11);
    V32_MM(v4, v12); V32_MM(v5, v13); V32_MM(v6, v14); V32_MM(v7, v15);
    V32_MM(v0, v4);  V32_MM(v1, v5);  V32_MM(v2, v6);  V32_MM(v3, v7);
    V32_MM(v8, v12); V32_MM(v9, v13); V32_MM(v10, v14); V32_MM(v11, v15);
    V32_MM(v0, v2);  V32_MM(v1, v3);  V32_MM(v4, v6);  V32_MM(v5, v7);
    V32_MM(v8, v10); V32_MM(v9, v11); V32_MM(v12, v14); V32_MM(v13, v15);
    V32_MM(v0, v1);  V32_MM(v2, v3);  V32_MM(v4, v5);  V32_MM(v6, v7);
    V32_MM(v8, v9);  V32_MM(v10, v11); V32_MM(v12, v13); V32_MM(v14, v15);
    V32_V_FINISH_PAIR(v0, v1, 0);   V32_V_FINISH_PAIR(v2, v3, 0);
    V32_V_FINISH_PAIR(v4, v5, 0);   V32_V_FINISH_PAIR(v6, v7, 0);
    V32_V_FINISH_PAIR(v8, v9, 0);   V32_V_FINISH_PAIR(v10, v11, 0);
    V32_V_FINISH_PAIR(v12, v13, 0); V32_V_FINISH_PAIR(v14, v15, 0);
    V32_STORE_TAIL(x, 60, n, v15);
    V32_STORE_TAIL(x, 56, n, v14);
    V32_STORE_TAIL(x, 52, n, v13);
    V32_STORE_TAIL(x, 48, n, v12);
    V32_STORE_TAIL(x, 44, n, v11);
    V32_STORE_TAIL(x, 40, n, v10);
    V32_STORE_TAIL(x, 36, n, v9);
    V32_STORE_TAIL(x, 32, n, v8);
    V32_STORE(x + 28, v7);
    V32_STORE(x + 24, v6);
    V32_STORE(x + 20, v5);
    V32_STORE(x + 16, v4);
    V32_STORE(x + 12, v3);
    V32_STORE(x + 8,  v2);
    V32_STORE(x + 4,  v1);
    V32_STORE(x + 0,  v0);
}
#endif /* V32_REGS_32 */

#if TTSORT_MAX_STACK_BYTES >= 2048
#ifdef V32_REGS_32
/* Single-pass 16-register M=16 vertical merge + 4x4 transpose-out for 32-reg NEON. */
TTSORT_NOINLINE static void V32_FN(vmerge16_transpose_out)(const V32_TY *tmp, V32_TY *out,
                                                           long long M_tot, long long rb, int down) {
    V32_VEC x0  = V32_LOAD(tmp + 0),  x1  = V32_LOAD(tmp + 4);
    V32_VEC x2  = V32_LOAD(tmp + 8),  x3  = V32_LOAD(tmp + 12);
    V32_VEC x4  = V32_LOAD(tmp + 16), x5  = V32_LOAD(tmp + 20);
    V32_VEC x6  = V32_LOAD(tmp + 24), x7  = V32_LOAD(tmp + 28);
    V32_VEC x8  = V32_LOAD(tmp + 32), x9  = V32_LOAD(tmp + 36);
    V32_VEC x10 = V32_LOAD(tmp + 40), x11 = V32_LOAD(tmp + 44);
    V32_VEC x12 = V32_LOAD(tmp + 48), x13 = V32_LOAD(tmp + 52);
    V32_VEC x14 = V32_LOAD(tmp + 56), x15 = V32_LOAD(tmp + 60);
    V32_MM(x0, x8);  V32_MM(x1, x9);  V32_MM(x2, x10); V32_MM(x3, x11);
    V32_MM(x4, x12); V32_MM(x5, x13); V32_MM(x6, x14); V32_MM(x7, x15);
    V32_MM(x0, x4);  V32_MM(x1, x5);  V32_MM(x2, x6);  V32_MM(x3, x7);
    V32_MM(x8, x12); V32_MM(x9, x13); V32_MM(x10, x14); V32_MM(x11, x15);
    V32_MM(x0, x2);  V32_MM(x1, x3);  V32_MM(x4, x6);  V32_MM(x5, x7);
    V32_MM(x8, x10); V32_MM(x9, x11); V32_MM(x12, x14); V32_MM(x13, x15);
    V32_MM(x0, x1);  V32_MM(x2, x3);  V32_MM(x4, x5);  V32_MM(x6, x7);
    V32_MM(x8, x9);  V32_MM(x10, x11); V32_MM(x12, x13); V32_MM(x14, x15);
    V32_TRANSPOSE4(x0, x1, x2, x3);
    V32_TRANSPOSE4(x4, x5, x6, x7);
    V32_TRANSPOSE4(x8, x9, x10, x11);
    V32_TRANSPOSE4(x12, x13, x14, x15);
    if (!down) {
        V32_STORE(out + 0 * M_tot + rb + 0,  x0);  V32_STORE(out + 0 * M_tot + rb + 4,  x4);
        V32_STORE(out + 0 * M_tot + rb + 8,  x8);  V32_STORE(out + 0 * M_tot + rb + 12, x12);
        V32_STORE(out + 1 * M_tot + rb + 0,  x1);  V32_STORE(out + 1 * M_tot + rb + 4,  x5);
        V32_STORE(out + 1 * M_tot + rb + 8,  x9);  V32_STORE(out + 1 * M_tot + rb + 12, x13);
        V32_STORE(out + 2 * M_tot + rb + 0,  x2);  V32_STORE(out + 2 * M_tot + rb + 4,  x6);
        V32_STORE(out + 2 * M_tot + rb + 8,  x10); V32_STORE(out + 2 * M_tot + rb + 12, x14);
        V32_STORE(out + 3 * M_tot + rb + 0,  x3);  V32_STORE(out + 3 * M_tot + rb + 4,  x7);
        V32_STORE(out + 3 * M_tot + rb + 8,  x11); V32_STORE(out + 3 * M_tot + rb + 12, x15);
    } else {
        long long dr = M_tot - 4 - rb;
        V32_STORE(out + 3 * M_tot + dr - 0,  V32_REV4(x0));  V32_STORE(out + 3 * M_tot + dr - 4,  V32_REV4(x4));
        V32_STORE(out + 3 * M_tot + dr - 8,  V32_REV4(x8));  V32_STORE(out + 3 * M_tot + dr - 12, V32_REV4(x12));
        V32_STORE(out + 2 * M_tot + dr - 0,  V32_REV4(x1));  V32_STORE(out + 2 * M_tot + dr - 4,  V32_REV4(x5));
        V32_STORE(out + 2 * M_tot + dr - 8,  V32_REV4(x9));  V32_STORE(out + 2 * M_tot + dr - 12, V32_REV4(x13));
        V32_STORE(out + 1 * M_tot + dr - 0,  V32_REV4(x2));  V32_STORE(out + 1 * M_tot + dr - 4,  V32_REV4(x6));
        V32_STORE(out + 1 * M_tot + dr - 8,  V32_REV4(x10)); V32_STORE(out + 1 * M_tot + dr - 12, V32_REV4(x14));
        V32_STORE(out + 0 * M_tot + dr - 0,  V32_REV4(x3));  V32_STORE(out + 0 * M_tot + dr - 4,  V32_REV4(x7));
        V32_STORE(out + 0 * M_tot + dr - 8,  V32_REV4(x11)); V32_STORE(out + 0 * M_tot + dr - 12, V32_REV4(x15));
    }
}
#endif

static void V32_FN(vmerge_transpose)(V32_TY *tmp, V32_TY *out, long long M, long long M_tot,
                                     long long rb, int down) {
    if (M == 8) {
        V32_VEC x0 = V32_LOAD(tmp + 0),  x1 = V32_LOAD(tmp + 4);
        V32_VEC x2 = V32_LOAD(tmp + 8),  x3 = V32_LOAD(tmp + 12);
        V32_VEC x4 = V32_LOAD(tmp + 16), x5 = V32_LOAD(tmp + 20);
        V32_VEC x6 = V32_LOAD(tmp + 24), x7 = V32_LOAD(tmp + 28);
        V32_MM(x0, x4); V32_MM(x1, x5); V32_MM(x2, x6); V32_MM(x3, x7);
        V32_MM(x0, x2); V32_MM(x1, x3); V32_MM(x4, x6); V32_MM(x5, x7);
        V32_MM(x0, x1); V32_MM(x2, x3); V32_MM(x4, x5); V32_MM(x6, x7);
        V32_TRANSPOSE4(x0, x1, x2, x3);
        V32_TRANSPOSE4(x4, x5, x6, x7);
        if (!down) {
            V32_STORE(out + 0 * M_tot + rb + 0, x0); V32_STORE(out + 0 * M_tot + rb + 4, x4);
            V32_STORE(out + 1 * M_tot + rb + 0, x1); V32_STORE(out + 1 * M_tot + rb + 4, x5);
            V32_STORE(out + 2 * M_tot + rb + 0, x2); V32_STORE(out + 2 * M_tot + rb + 4, x6);
            V32_STORE(out + 3 * M_tot + rb + 0, x3); V32_STORE(out + 3 * M_tot + rb + 4, x7);
        } else {
            long long dr = M_tot - 4 - rb;
            V32_STORE(out + 3 * M_tot + dr - 0, V32_REV4(x0));
            V32_STORE(out + 3 * M_tot + dr - 4, V32_REV4(x4));
            V32_STORE(out + 2 * M_tot + dr - 0, V32_REV4(x1));
            V32_STORE(out + 2 * M_tot + dr - 4, V32_REV4(x5));
            V32_STORE(out + 1 * M_tot + dr - 0, V32_REV4(x2));
            V32_STORE(out + 1 * M_tot + dr - 4, V32_REV4(x6));
            V32_STORE(out + 0 * M_tot + dr - 0, V32_REV4(x3));
            V32_STORE(out + 0 * M_tot + dr - 4, V32_REV4(x7));
        }
        return;
    }
#ifdef V32_REGS_32
    if (M == 16) {
        V32_FN(vmerge16_transpose_out)(tmp, out, M_tot, rb, down);
        return;
    }
    if (M == 32) {
        for (int i = 0; i < 64; i += 4) {
            V32_VEC a = V32_LOAD(tmp + i), b = V32_LOAD(tmp + 64 + i);
            V32_MM(a, b);
            V32_STORE(tmp + i, a); V32_STORE(tmp + 64 + i, b);
        }
        V32_FN(vmerge16_transpose_out)(tmp, out, M_tot, rb, down);
        V32_FN(vmerge16_transpose_out)(tmp + 64, out, M_tot, rb + 16, down);
        return;
    }
    if (M == 64) {
        V32_FN(2stage_4)(tmp, 64, 0);
        for (int i = 0; i < 4; i++)
            V32_FN(vmerge16_transpose_out)(tmp + 64 * i, out, M_tot, rb + 16 * i, down);
        return;
    }
#else
    if (M == 16) {
        for (int i = 0; i < 32; i += 4) {
            V32_VEC a = V32_LOAD(tmp + i), b = V32_LOAD(tmp + 32 + i);
            V32_MM(a, b);
            V32_STORE(tmp + i, a); V32_STORE(tmp + 32 + i, b);
        }
        V32_FN(vmerge_transpose)(tmp, out, 8, M_tot, rb, down);
        V32_FN(vmerge_transpose)(tmp + 32, out, 8, M_tot, rb + 8, down);
        return;
    }
    if (M == 32) {
        V32_FN(2stage_4)(tmp, 32, 0);
        for (int i = 0; i < 4; i++)
            V32_FN(vmerge_transpose)(tmp + 32 * i, out, 8, M_tot, rb + 8 * i, down);
        return;
    }
#endif
    long long P = M >> 3, p = P * 4;
    V32_FN(3stage_8_up)(tmp, p, p);
    for (int i = 0; i < 8; i++)
        V32_FN(vmerge_transpose)(tmp + p * i, out, P, M_tot, rb + P * i, down);
}

#define DEF_V32_R_1ST2(NAME, RFN) \
TTSORT_NOINLINE static void NAME(const V32_TY *src, V32_TY *dst, long long M) { \
    long long H = M >> 1, h = H * 4; \
    for (long long i = 0; i < (H >> 1); i++) { \
        long long o1 = i * 4, o2 = (H - 1 - i) * 4; \
        V32_VEC a0 = V32_LOAD(src + o1), b1 = V32_LOAD(src + h + o2); RFN(&a0, &b1); \
        V32_VEC b0 = V32_LOAD(src + o2), a1 = V32_LOAD(src + h + o1); RFN(&b0, &a1); \
        V32_MM(a0, a1); V32_MM(b0, b1); \
        V32_STORE(dst + o1, a0); V32_STORE(dst + h + o1, a1); \
        V32_STORE(dst + o2, b0); V32_STORE(dst + h + o2, b1); \
    } \
}

#define DEF_V32_R_2ST4(NAME, RFN) \
TTSORT_NOINLINE static void NAME(const V32_TY *src, V32_TY *dst, long long M) { \
    long long Q = M >> 2, q = Q * 4; \
    for (long long i = 0; i < (Q >> 1); i++) { \
        long long o1 = i * 4, o2 = (Q - 1 - i) * 4; \
        V32_VEC a0 = V32_LOAD(src + 0 * q + o1), b3 = V32_LOAD(src + 3 * q + o2); RFN(&a0, &b3); \
        V32_VEC a1 = V32_LOAD(src + 1 * q + o1), b2 = V32_LOAD(src + 2 * q + o2); RFN(&a1, &b2); \
        V32_VEC b0 = V32_LOAD(src + 0 * q + o2), a3 = V32_LOAD(src + 3 * q + o1); RFN(&b0, &a3); \
        V32_VEC b1 = V32_LOAD(src + 1 * q + o2), a2 = V32_LOAD(src + 2 * q + o1); RFN(&b1, &a2); \
        V32_MM(a0, a2); V32_MM(a1, a3); V32_MM(a0, a1); V32_MM(a2, a3); \
        V32_STORE(dst + 0 * q + o1, a0); V32_STORE(dst + 1 * q + o1, a1); \
        V32_STORE(dst + 2 * q + o1, a2); V32_STORE(dst + 3 * q + o1, a3); \
        V32_MM(b0, b2); V32_MM(b1, b3); V32_MM(b0, b1); V32_MM(b2, b3); \
        V32_STORE(dst + 0 * q + o2, b0); V32_STORE(dst + 1 * q + o2, b1); \
        V32_STORE(dst + 2 * q + o2, b2); V32_STORE(dst + 3 * q + o2, b3); \
    } \
}

#define DEF_V32_R_ST3(NAME, RFN) \
TTSORT_NOINLINE static void NAME(const V32_TY *src, V32_TY *dst, long long R) { \
    long long r = R * 4; \
    for (long long i = 0; i < (R >> 1); i++) { \
        long long o1 = i * 4, o2 = (R - 1 - i) * 4; \
        V32_VEC a0 = V32_LOAD(src + 0 * r + o1), b2 = V32_LOAD(src + 2 * r + o2); RFN(&a0, &b2); \
        V32_VEC a1 = V32_LOAD(src + 1 * r + o1), b1 = V32_LOAD(src + 1 * r + o2); RFN(&a1, &b1); \
        V32_VEC b0 = V32_LOAD(src + 0 * r + o2), a2 = V32_LOAD(src + 2 * r + o1); RFN(&b0, &a2); \
        V32_MM(a0, a2); V32_MM(a0, a1); V32_MM(a1, a2); \
        V32_STORE(dst + 0 * r + o1, a0); V32_STORE(dst + 1 * r + o1, a1); V32_STORE(dst + 2 * r + o1, a2); \
        V32_MM(b0, b2); V32_MM(b0, b1); V32_MM(b1, b2); \
        V32_STORE(dst + 0 * r + o2, b0); V32_STORE(dst + 1 * r + o2, b1); V32_STORE(dst + 2 * r + o2, b2); \
    } \
}

#ifdef V32_REGS_32
#define DEF_V32_R_3ST8(NAME, RFN) \
TTSORT_NOINLINE static void NAME(const V32_TY *src, V32_TY *dst, long long M) { \
    long long P = M >> 3, p = P * 4; \
    for (long long i = 0; i < (P >> 1); i++) { \
        long long o1 = i * 4, o2 = (P - 1 - i) * 4; \
        V32_VEC a0 = V32_LOAD(src + 0 * p + o1), b7 = V32_LOAD(src + 7 * p + o2); RFN(&a0, &b7); \
        V32_VEC a1 = V32_LOAD(src + 1 * p + o1), b6 = V32_LOAD(src + 6 * p + o2); RFN(&a1, &b6); \
        V32_VEC a2 = V32_LOAD(src + 2 * p + o1), b5 = V32_LOAD(src + 5 * p + o2); RFN(&a2, &b5); \
        V32_VEC a3 = V32_LOAD(src + 3 * p + o1), b4 = V32_LOAD(src + 4 * p + o2); RFN(&a3, &b4); \
        V32_STORE(dst + 7 * p + o2, b7); V32_STORE(dst + 6 * p + o2, b6); \
        V32_STORE(dst + 5 * p + o2, b5); V32_STORE(dst + 4 * p + o2, b4); \
        V32_BARRIER(); \
        V32_VEC b0 = V32_LOAD(src + 0 * p + o2), a7 = V32_LOAD(src + 7 * p + o1); RFN(&b0, &a7); \
        V32_VEC b1 = V32_LOAD(src + 1 * p + o2), a6 = V32_LOAD(src + 6 * p + o1); RFN(&b1, &a6); \
        V32_VEC b2 = V32_LOAD(src + 2 * p + o2), a5 = V32_LOAD(src + 5 * p + o1); RFN(&b2, &a5); \
        V32_VEC b3 = V32_LOAD(src + 3 * p + o2), a4 = V32_LOAD(src + 4 * p + o1); RFN(&b3, &a4); \
        V32_STORE(dst + 0 * p + o2, b0); V32_STORE(dst + 1 * p + o2, b1); \
        V32_STORE(dst + 2 * p + o2, b2); V32_STORE(dst + 3 * p + o2, b3); \
        V32_BARRIER(); \
        V32_MM(a0, a4); V32_MM(a1, a5); V32_MM(a2, a6); V32_MM(a3, a7); \
        V32_MM(a0, a2); V32_MM(a1, a3); V32_MM(a4, a6); V32_MM(a5, a7); \
        V32_MM(a0, a1); V32_MM(a2, a3); V32_MM(a4, a5); V32_MM(a6, a7); \
        V32_STORE(dst + 0 * p + o1, a0); V32_STORE(dst + 1 * p + o1, a1); \
        V32_STORE(dst + 2 * p + o1, a2); V32_STORE(dst + 3 * p + o1, a3); \
        V32_STORE(dst + 4 * p + o1, a4); V32_STORE(dst + 5 * p + o1, a5); \
        V32_STORE(dst + 6 * p + o1, a6); V32_STORE(dst + 7 * p + o1, a7); \
        V32_BARRIER(); \
        b0 = V32_LOAD(dst + 0 * p + o2); b1 = V32_LOAD(dst + 1 * p + o2); \
        b2 = V32_LOAD(dst + 2 * p + o2); b3 = V32_LOAD(dst + 3 * p + o2); \
        b4 = V32_LOAD(dst + 4 * p + o2); b5 = V32_LOAD(dst + 5 * p + o2); \
        b6 = V32_LOAD(dst + 6 * p + o2); b7 = V32_LOAD(dst + 7 * p + o2); \
        V32_MM(b0, b4); V32_MM(b1, b5); V32_MM(b2, b6); V32_MM(b3, b7); \
        V32_MM(b0, b2); V32_MM(b1, b3); V32_MM(b4, b6); V32_MM(b5, b7); \
        V32_MM(b0, b1); V32_MM(b2, b3); V32_MM(b4, b5); V32_MM(b6, b7); \
        V32_STORE(dst + 0 * p + o2, b0); V32_STORE(dst + 1 * p + o2, b1); \
        V32_STORE(dst + 2 * p + o2, b2); V32_STORE(dst + 3 * p + o2, b3); \
        V32_STORE(dst + 4 * p + o2, b4); V32_STORE(dst + 5 * p + o2, b5); \
        V32_STORE(dst + 6 * p + o2, b6); V32_STORE(dst + 7 * p + o2, b7); \
    } \
}

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define V32_PIN_PTRS(a, b, c, d) __asm__("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d))
#define V32_PIN_VEC(v)           __asm__("" : "+w"(v))
#else
#define V32_PIN_PTRS(a, b, c, d) ((void)0)
#define V32_PIN_VEC(v)           ((void)0)
#endif

/* Zero-stack 16-register 4-stage 16-way fused bitonic-R pass for 32-reg NEON. */
#define DEF_V32_R_4ST16(NAME, RFN) \
TTSORT_NOINLINE static void NAME(const V32_TY *src, V32_TY *dst, long long M) { \
    long long P = M >> 4, p = P * 4; \
    for (long long i = 0; i < (P >> 1); i++) { \
        long long o1 = i * 4, o2 = (P - 1 - i) * 4; \
        const V32_TY *s1 = src + o1, *s2 = src + o2; \
        V32_TY *d1 = dst + o1, *d2 = dst + o2; \
        V32_PIN_PTRS(s1, s2, d1, d2); \
        V32_VEC a0  = V32_LOAD(s1 + 0 * p),  t = V32_LOAD(s2 + 15 * p); RFN(&a0,  &t); V32_PIN_VEC(a0);  V32_STORE(d2 + 15 * p, t); \
        V32_VEC a1  = V32_LOAD(s1 + 1 * p);  t = V32_LOAD(s2 + 14 * p); RFN(&a1,  &t); V32_PIN_VEC(a1);  V32_STORE(d2 + 14 * p, t); \
        V32_VEC a2  = V32_LOAD(s1 + 2 * p);  t = V32_LOAD(s2 + 13 * p); RFN(&a2,  &t); V32_PIN_VEC(a2);  V32_STORE(d2 + 13 * p, t); \
        V32_VEC a3  = V32_LOAD(s1 + 3 * p);  t = V32_LOAD(s2 + 12 * p); RFN(&a3,  &t); V32_PIN_VEC(a3);  V32_STORE(d2 + 12 * p, t); V32_BARRIER(); \
        V32_VEC a4  = V32_LOAD(s1 + 4 * p);  t = V32_LOAD(s2 + 11 * p); RFN(&a4,  &t); V32_PIN_VEC(a4);  V32_STORE(d2 + 11 * p, t); \
        V32_VEC a5  = V32_LOAD(s1 + 5 * p);  t = V32_LOAD(s2 + 10 * p); RFN(&a5,  &t); V32_PIN_VEC(a5);  V32_STORE(d2 + 10 * p, t); \
        V32_VEC a6  = V32_LOAD(s1 + 6 * p);  t = V32_LOAD(s2 + 9 * p);  RFN(&a6,  &t); V32_PIN_VEC(a6);  V32_STORE(d2 + 9 * p,  t); \
        V32_VEC a7  = V32_LOAD(s1 + 7 * p);  t = V32_LOAD(s2 + 8 * p);  RFN(&a7,  &t); V32_PIN_VEC(a7);  V32_STORE(d2 + 8 * p,  t); V32_BARRIER(); \
        V32_VEC a15 = V32_LOAD(s1 + 15 * p); t = V32_LOAD(s2 + 0 * p);  RFN(&t, &a15); V32_PIN_VEC(a15); V32_STORE(d2 + 0 * p,  t); \
        V32_VEC a14 = V32_LOAD(s1 + 14 * p); t = V32_LOAD(s2 + 1 * p);  RFN(&t, &a14); V32_PIN_VEC(a14); V32_STORE(d2 + 1 * p,  t); \
        V32_VEC a13 = V32_LOAD(s1 + 13 * p); t = V32_LOAD(s2 + 2 * p);  RFN(&t, &a13); V32_PIN_VEC(a13); V32_STORE(d2 + 2 * p,  t); \
        V32_VEC a12 = V32_LOAD(s1 + 12 * p); t = V32_LOAD(s2 + 3 * p);  RFN(&t, &a12); V32_PIN_VEC(a12); V32_STORE(d2 + 3 * p,  t); V32_BARRIER(); \
        V32_VEC a11 = V32_LOAD(s1 + 11 * p); t = V32_LOAD(s2 + 4 * p);  RFN(&t, &a11); V32_PIN_VEC(a11); V32_STORE(d2 + 4 * p,  t); \
        V32_VEC a10 = V32_LOAD(s1 + 10 * p); t = V32_LOAD(s2 + 5 * p);  RFN(&t, &a10); V32_PIN_VEC(a10); V32_STORE(d2 + 5 * p,  t); \
        V32_VEC a9  = V32_LOAD(s1 + 9 * p);  t = V32_LOAD(s2 + 6 * p);  RFN(&t, &a9);  V32_PIN_VEC(a9);  V32_STORE(d2 + 6 * p,  t); \
        V32_VEC a8  = V32_LOAD(s1 + 8 * p);  t = V32_LOAD(s2 + 7 * p);  RFN(&t, &a8);  V32_PIN_VEC(a8);  V32_STORE(d2 + 7 * p,  t); \
        V32_BARRIER(); \
        V32_MM(a0, a8);  V32_MM(a1, a9);  V32_MM(a2, a10); V32_MM(a3, a11); \
        V32_MM(a4, a12); V32_MM(a5, a13); V32_MM(a6, a14); V32_MM(a7, a15); \
        V32_MM(a0, a4);  V32_MM(a1, a5);  V32_MM(a2, a6);  V32_MM(a3, a7); \
        V32_MM(a8, a12); V32_MM(a9, a13); V32_MM(a10, a14); V32_MM(a11, a15); \
        V32_MM(a0, a2);  V32_MM(a1, a3);  V32_MM(a4, a6);  V32_MM(a5, a7); \
        V32_MM(a8, a10); V32_MM(a9, a11); V32_MM(a12, a14); V32_MM(a13, a15); \
        V32_MM(a0, a1);  V32_MM(a2, a3);  V32_MM(a4, a5);  V32_MM(a6, a7); \
        V32_MM(a8, a9);  V32_MM(a10, a11); V32_MM(a12, a13); V32_MM(a14, a15); \
        V32_STORE(d1 + 0 * p, a0);   V32_STORE(d1 + 1 * p, a1); \
        V32_STORE(d1 + 2 * p, a2);   V32_STORE(d1 + 3 * p, a3); \
        V32_STORE(d1 + 4 * p, a4);   V32_STORE(d1 + 5 * p, a5); \
        V32_STORE(d1 + 6 * p, a6);   V32_STORE(d1 + 7 * p, a7); \
        V32_STORE(d1 + 8 * p, a8);   V32_STORE(d1 + 9 * p, a9); \
        V32_STORE(d1 + 10 * p, a10); V32_STORE(d1 + 11 * p, a11); \
        V32_STORE(d1 + 12 * p, a12); V32_STORE(d1 + 13 * p, a13); \
        V32_STORE(d1 + 14 * p, a14); V32_STORE(d1 + 15 * p, a15); \
        V32_BARRIER(); \
        a0  = V32_LOAD(d2 + 0 * p);  a1  = V32_LOAD(d2 + 1 * p); \
        a2  = V32_LOAD(d2 + 2 * p);  a3  = V32_LOAD(d2 + 3 * p); \
        a4  = V32_LOAD(d2 + 4 * p);  a5  = V32_LOAD(d2 + 5 * p); \
        a6  = V32_LOAD(d2 + 6 * p);  a7  = V32_LOAD(d2 + 7 * p); \
        a8  = V32_LOAD(d2 + 8 * p);  a9  = V32_LOAD(d2 + 9 * p); \
        a10 = V32_LOAD(d2 + 10 * p); a11 = V32_LOAD(d2 + 11 * p); \
        a12 = V32_LOAD(d2 + 12 * p); a13 = V32_LOAD(d2 + 13 * p); \
        a14 = V32_LOAD(d2 + 14 * p); a15 = V32_LOAD(d2 + 15 * p); \
        V32_MM(a0, a8);  V32_MM(a1, a9);  V32_MM(a2, a10); V32_MM(a3, a11); \
        V32_MM(a4, a12); V32_MM(a5, a13); V32_MM(a6, a14); V32_MM(a7, a15); \
        V32_MM(a0, a4);  V32_MM(a1, a5);  V32_MM(a2, a6);  V32_MM(a3, a7); \
        V32_MM(a8, a12); V32_MM(a9, a13); V32_MM(a10, a14); V32_MM(a11, a15); \
        V32_MM(a0, a2);  V32_MM(a1, a3);  V32_MM(a4, a6);  V32_MM(a5, a7); \
        V32_MM(a8, a10); V32_MM(a9, a11); V32_MM(a12, a14); V32_MM(a13, a15); \
        V32_MM(a0, a1);  V32_MM(a2, a3);  V32_MM(a4, a5);  V32_MM(a6, a7); \
        V32_MM(a8, a9);  V32_MM(a10, a11); V32_MM(a12, a13); V32_MM(a14, a15); \
        V32_STORE(d2 + 0 * p, a0);   V32_STORE(d2 + 1 * p, a1); \
        V32_STORE(d2 + 2 * p, a2);   V32_STORE(d2 + 3 * p, a3); \
        V32_STORE(d2 + 4 * p, a4);   V32_STORE(d2 + 5 * p, a5); \
        V32_STORE(d2 + 6 * p, a6);   V32_STORE(d2 + 7 * p, a7); \
        V32_STORE(d2 + 8 * p, a8);   V32_STORE(d2 + 9 * p, a9); \
        V32_STORE(d2 + 10 * p, a10); V32_STORE(d2 + 11 * p, a11); \
        V32_STORE(d2 + 12 * p, a12); V32_STORE(d2 + 13 * p, a13); \
        V32_STORE(d2 + 14 * p, a14); V32_STORE(d2 + 15 * p, a15); \
    } \
}

/* Zero-stack 12-register 12-way cyclic (st3 + 2-stage) bitonic-R pass for 32-reg NEON
 * (eliminates 2 full memory passes at SUPERCOP headline N=768, M=192=12*16). */
#define DEF_V32_R_ST12(NAME, RFN) \
TTSORT_NOINLINE static void NAME(const V32_TY *src, V32_TY *dst, long long S) { \
    long long s = S * 4; \
    for (long long i = 0; i < (S >> 1); i++) { \
        long long o1 = i * 4, o2 = (S - 1 - i) * 4; \
        V32_VEC a0  = V32_LOAD(src + 0 * s + o1),  t = V32_LOAD(src + 11 * s + o2); RFN(&a0,  &t); V32_STORE(dst + 11 * s + o2, t); \
        V32_VEC a1  = V32_LOAD(src + 1 * s + o1);  t = V32_LOAD(src + 10 * s + o2); RFN(&a1,  &t); V32_STORE(dst + 10 * s + o2, t); \
        V32_VEC a2  = V32_LOAD(src + 2 * s + o1);  t = V32_LOAD(src + 9 * s + o2);  RFN(&a2,  &t); V32_STORE(dst + 9 * s + o2,  t); \
        V32_VEC a3  = V32_LOAD(src + 3 * s + o1);  t = V32_LOAD(src + 8 * s + o2);  RFN(&a3,  &t); V32_STORE(dst + 8 * s + o2,  t); \
        V32_VEC a4  = V32_LOAD(src + 4 * s + o1);  t = V32_LOAD(src + 7 * s + o2);  RFN(&a4,  &t); V32_STORE(dst + 7 * s + o2,  t); \
        V32_VEC a5  = V32_LOAD(src + 5 * s + o1);  t = V32_LOAD(src + 6 * s + o2);  RFN(&a5,  &t); V32_STORE(dst + 6 * s + o2,  t); \
        V32_VEC a11 = V32_LOAD(src + 11 * s + o1); t = V32_LOAD(src + 0 * s + o2);  RFN(&t, &a11); V32_STORE(dst + 0 * s + o2,  t); \
        V32_VEC a10 = V32_LOAD(src + 10 * s + o1); t = V32_LOAD(src + 1 * s + o2);  RFN(&t, &a10); V32_STORE(dst + 1 * s + o2,  t); \
        V32_VEC a9  = V32_LOAD(src + 9 * s + o1);  t = V32_LOAD(src + 2 * s + o2);  RFN(&t, &a9);  V32_STORE(dst + 2 * s + o2,  t); \
        V32_VEC a8  = V32_LOAD(src + 8 * s + o1);  t = V32_LOAD(src + 3 * s + o2);  RFN(&t, &a8);  V32_STORE(dst + 3 * s + o2,  t); \
        V32_VEC a7  = V32_LOAD(src + 7 * s + o1);  t = V32_LOAD(src + 4 * s + o2);  RFN(&t, &a7);  V32_STORE(dst + 4 * s + o2,  t); \
        V32_VEC a6  = V32_LOAD(src + 6 * s + o1);  t = V32_LOAD(src + 5 * s + o2);  RFN(&t, &a6);  V32_STORE(dst + 5 * s + o2,  t); \
        V32_BARRIER(); \
        V32_MM(a0, a8); V32_MM(a1, a9); V32_MM(a2, a10); V32_MM(a3, a11); \
        V32_MM(a0, a4); V32_MM(a1, a5); V32_MM(a2, a6);  V32_MM(a3, a7); \
        V32_MM(a4, a8); V32_MM(a5, a9); V32_MM(a6, a10); V32_MM(a7, a11); \
        V32_MM(a0, a2); V32_MM(a1, a3); V32_MM(a0, a1);  V32_MM(a2, a3); \
        V32_MM(a4, a6); V32_MM(a5, a7); V32_MM(a4, a5);  V32_MM(a6, a7); \
        V32_MM(a8, a10); V32_MM(a9, a11); V32_MM(a8, a9); V32_MM(a10, a11); \
        V32_STORE(dst + 0 * s + o1, a0);   V32_STORE(dst + 1 * s + o1, a1); \
        V32_STORE(dst + 2 * s + o1, a2);   V32_STORE(dst + 3 * s + o1, a3); \
        V32_STORE(dst + 4 * s + o1, a4);   V32_STORE(dst + 5 * s + o1, a5); \
        V32_STORE(dst + 6 * s + o1, a6);   V32_STORE(dst + 7 * s + o1, a7); \
        V32_STORE(dst + 8 * s + o1, a8);   V32_STORE(dst + 9 * s + o1, a9); \
        V32_STORE(dst + 10 * s + o1, a10); V32_STORE(dst + 11 * s + o1, a11); \
        V32_BARRIER(); \
        a0  = V32_LOAD(dst + 0 * s + o2);  a1  = V32_LOAD(dst + 1 * s + o2); \
        a2  = V32_LOAD(dst + 2 * s + o2);  a3  = V32_LOAD(dst + 3 * s + o2); \
        a4  = V32_LOAD(dst + 4 * s + o2);  a5  = V32_LOAD(dst + 5 * s + o2); \
        a6  = V32_LOAD(dst + 6 * s + o2);  a7  = V32_LOAD(dst + 7 * s + o2); \
        a8  = V32_LOAD(dst + 8 * s + o2);  a9  = V32_LOAD(dst + 9 * s + o2); \
        a10 = V32_LOAD(dst + 10 * s + o2); a11 = V32_LOAD(dst + 11 * s + o2); \
        V32_MM(a0, a8); V32_MM(a1, a9); V32_MM(a2, a10); V32_MM(a3, a11); \
        V32_MM(a0, a4); V32_MM(a1, a5); V32_MM(a2, a6);  V32_MM(a3, a7); \
        V32_MM(a4, a8); V32_MM(a5, a9); V32_MM(a6, a10); V32_MM(a7, a11); \
        V32_MM(a0, a2); V32_MM(a1, a3); V32_MM(a0, a1);  V32_MM(a2, a3); \
        V32_MM(a4, a6); V32_MM(a5, a7); V32_MM(a4, a5);  V32_MM(a6, a7); \
        V32_MM(a8, a10); V32_MM(a9, a11); V32_MM(a8, a9); V32_MM(a10, a11); \
        V32_STORE(dst + 0 * s + o2, a0);   V32_STORE(dst + 1 * s + o2, a1); \
        V32_STORE(dst + 2 * s + o2, a2);   V32_STORE(dst + 3 * s + o2, a3); \
        V32_STORE(dst + 4 * s + o2, a4);   V32_STORE(dst + 5 * s + o2, a5); \
        V32_STORE(dst + 6 * s + o2, a6);   V32_STORE(dst + 7 * s + o2, a7); \
        V32_STORE(dst + 8 * s + o2, a8);   V32_STORE(dst + 9 * s + o2, a9); \
        V32_STORE(dst + 10 * s + o2, a10); V32_STORE(dst + 11 * s + o2, a11); \
    } \
}

#define DEF_V32_R_ST6(NAME, RFN) \
TTSORT_NOINLINE static void NAME(const V32_TY *src, V32_TY *dst, long long R) { \
    long long r = R * 4; \
    for (long long i = 0; i < (R >> 1); i++) { \
        long long o1 = i * 4, o2 = (R - 1 - i) * 4; \
        V32_VEC a0 = V32_LOAD(src + 0 * r + o1), b5 = V32_LOAD(src + 5 * r + o2); RFN(&a0, &b5); \
        V32_VEC a1 = V32_LOAD(src + 1 * r + o1), b4 = V32_LOAD(src + 4 * r + o2); RFN(&a1, &b4); \
        V32_VEC a2 = V32_LOAD(src + 2 * r + o1), b3 = V32_LOAD(src + 3 * r + o2); RFN(&a2, &b3); \
        V32_VEC b0 = V32_LOAD(src + 0 * r + o2), a5 = V32_LOAD(src + 5 * r + o1); RFN(&b0, &a5); \
        V32_VEC b1 = V32_LOAD(src + 1 * r + o2), a4 = V32_LOAD(src + 4 * r + o1); RFN(&b1, &a4); \
        V32_VEC b2 = V32_LOAD(src + 2 * r + o2), a3 = V32_LOAD(src + 3 * r + o1); RFN(&b2, &a3); \
        V32_MM(a0, a3); V32_MM(a1, a4); V32_MM(a2, a5); \
        V32_MM(a0, a2); V32_MM(a0, a1); V32_MM(a1, a2); \
        V32_MM(a3, a5); V32_MM(a3, a4); V32_MM(a4, a5); \
        V32_STORE(dst + 0 * r + o1, a0); V32_STORE(dst + 1 * r + o1, a1); V32_STORE(dst + 2 * r + o1, a2); \
        V32_STORE(dst + 3 * r + o1, a3); V32_STORE(dst + 4 * r + o1, a4); V32_STORE(dst + 5 * r + o1, a5); \
        V32_MM(b0, b3); V32_MM(b1, b4); V32_MM(b2, b5); \
        V32_MM(b0, b2); V32_MM(b0, b1); V32_MM(b1, b2); \
        V32_MM(b3, b5); V32_MM(b3, b4); V32_MM(b4, b5); \
        V32_STORE(dst + 0 * r + o2, b0); V32_STORE(dst + 1 * r + o2, b1); V32_STORE(dst + 2 * r + o2, b2); \
        V32_STORE(dst + 3 * r + o2, b3); V32_STORE(dst + 4 * r + o2, b4); V32_STORE(dst + 5 * r + o2, b5); \
    } \
}
#else
#define DEF_V32_R_ST6(NAME, RFN) \
TTSORT_NOINLINE static void NAME(const V32_TY *src, V32_TY *dst, long long R) { \
    long long r = R * 4, r2 = r * 2, r3 = r * 3; \
    TTSORT_ALIGN64 V32_TY tb[24]; \
    const V32_TY *s1 = src, *s2 = src + (R - 1) * 4; \
    V32_TY *d1 = dst, *d2 = dst + (R - 1) * 4; \
    for (long long i = 0; i < (R >> 1); i++, s1 += 4, s2 -= 4, d1 += 4, d2 -= 4) { \
        const V32_TY *s1h = s1 + r3, *s2h = s2 + r3; \
        V32_VEC a0 = V32_LOAD(s1),      t0 = V32_LOAD(s2h + r2); RFN(&a0, &t0); V32_STORE(tb + 20, t0); \
        V32_VEC a1 = V32_LOAD(s1 + r),  t1 = V32_LOAD(s2h + r);  RFN(&a1, &t1); V32_STORE(tb + 16, t1); \
        V32_VEC a2 = V32_LOAD(s1 + r2), t2 = V32_LOAD(s2h);      RFN(&a2, &t2); V32_STORE(tb + 12, t2); \
        V32_VEC a5 = V32_LOAD(s1h + r2); t0 = V32_LOAD(s2);      RFN(&t0, &a5); V32_STORE(tb + 0,  t0); \
        V32_VEC a4 = V32_LOAD(s1h + r);  t1 = V32_LOAD(s2 + r);  RFN(&t1, &a4); V32_STORE(tb + 4,  t1); \
        V32_VEC a3 = V32_LOAD(s1h);      t2 = V32_LOAD(s2 + r2); RFN(&t2, &a3); V32_STORE(tb + 8,  t2); \
        V32_MM(a0, a3); V32_MM(a1, a4); V32_MM(a2, a5); \
        V32_MM(a0, a2); V32_MM(a0, a1); V32_MM(a1, a2); \
        V32_MM(a3, a5); V32_MM(a3, a4); V32_MM(a4, a5); \
        V32_TY *d1h = d1 + r3; \
        V32_STORE(d1, a0); V32_STORE(d1 + r, a1); V32_STORE(d1 + r2, a2); \
        V32_STORE(d1h, a3); V32_STORE(d1h + r, a4); V32_STORE(d1h + r2, a5); \
        a0 = V32_LOAD(tb + 0);  a1 = V32_LOAD(tb + 4);  a2 = V32_LOAD(tb + 8); \
        a3 = V32_LOAD(tb + 12); a4 = V32_LOAD(tb + 16); a5 = V32_LOAD(tb + 20); \
        V32_MM(a0, a3); V32_MM(a1, a4); V32_MM(a2, a5); \
        V32_MM(a0, a2); V32_MM(a0, a1); V32_MM(a1, a2); \
        V32_MM(a3, a5); V32_MM(a3, a4); V32_MM(a4, a5); \
        V32_TY *d2h = d2 + r3; \
        V32_STORE(d2, a0); V32_STORE(d2 + r, a1); V32_STORE(d2 + r2, a2); \
        V32_STORE(d2h, a3); V32_STORE(d2h + r, a4); V32_STORE(d2h + r2, a5); \
    } \
    ttsort_secure_zero(tb, sizeof tb); \
}
#endif

DEF_V32_R_1ST2(V32_FN(r1_1st2), V32_FN(r1))
DEF_V32_R_1ST2(V32_FN(r2_1st2), V32_FN(r2))
DEF_V32_R_2ST4(V32_FN(r1_2st4), V32_FN(r1))
DEF_V32_R_2ST4(V32_FN(r2_2st4), V32_FN(r2))
#ifdef V32_REGS_32
DEF_V32_R_3ST8(V32_FN(r1_3st8), V32_FN(r1))
DEF_V32_R_3ST8(V32_FN(r2_3st8), V32_FN(r2))
DEF_V32_R_4ST16(V32_FN(r1_4st16), V32_FN(r1))
DEF_V32_R_4ST16(V32_FN(r2_4st16), V32_FN(r2))
DEF_V32_R_ST12(V32_FN(r1_st12), V32_FN(r1))
DEF_V32_R_ST12(V32_FN(r2_st12), V32_FN(r2))
#undef DEF_V32_R_3ST8
#undef DEF_V32_R_4ST16
#undef V32_PIN_PTRS
#undef V32_PIN_VEC
#undef DEF_V32_R_ST12
#endif
DEF_V32_R_ST3(V32_FN(r1_st3), V32_FN(r1))
DEF_V32_R_ST3(V32_FN(r2_st3), V32_FN(r2))
DEF_V32_R_ST6(V32_FN(r1_st6), V32_FN(r1))
DEF_V32_R_ST6(V32_FN(r2_st6), V32_FN(r2))
#undef DEF_V32_R_1ST2
#undef DEF_V32_R_2ST4
#undef DEF_V32_R_ST3
#undef DEF_V32_R_ST6

static void V32_FN(vpm_finish_buf_3x)(V32_TY *x, V32_TY *tmp, long long M, int down) {
    V32_FN(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
#ifdef V32_REGS_32
    if (ctz >= 5) {
        long long S = 1LL << (ctz - 2), s = S * 4;
        V32_FN(r1_st12)(x, x, S); for (int i = 0; i < 12; i++) V32_FN(vmerge_up)(x + s * i, S);
        V32_FN(r2_st12)(x, tmp, S);
        for (int i = 0; i < 12; i++) V32_FN(vmerge_transpose)(tmp + s * i, x, S, M, S * i, down);
        return;
    }
    if (ctz == 4) {
        long long R = 8, r = 32;
        V32_FN(r1_st6)(x, x, R); for (int i = 0; i < 6; i++) V32_FN(vmerge_up)(x + r * i, R);
        V32_FN(r2_st6)(x, tmp, R);
        for (int i = 0; i < 6; i++) V32_FN(vmerge_transpose)(tmp + r * i, x, R, M, R * i, down);
        return;
    }
#else
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
    if (mod3 == 1 && ctz >= 4) {
        long long R = 1LL << (ctz - 1), r = R * 4;
        V32_FN(r1_st6)(x, x, R); for (int i = 0; i < 6; i++) V32_FN(vmerge_up)(x + r * i, R);
        V32_FN(r2_st6)(x, tmp, R);
        for (int i = 0; i < 6; i++) V32_FN(vmerge_transpose)(tmp + r * i, x, R, M, R * i, down);
        return;
    }
#endif
    long long R = 1LL << ctz, r = R * 4;
    V32_FN(r1_st3)(x, x, R); for (int i = 0; i < 3; i++) V32_FN(vmerge_up)(x + r * i, R);
    V32_FN(r2_st3)(x, tmp, R);
    for (int i = 0; i < 3; i++) V32_FN(vmerge_transpose)(tmp + r * i, x, R, M, R * i, down);
}

static void V32_FN(vpm_finish_buf)(V32_TY *x, V32_TY *tmp, long long M, int down) {
    V32_FN(vpm_vsort)(x, M);
    int ctz = ttsort_ctz64((uint64_t)M);
    int mod3 = ctz - 3 * ((ctz * 43) >> 7);
#ifdef V32_REGS_32
    if (M >= 128 && (M == 128 || M == 256 || mod3 == 1)) {
        long long P = M >> 4, p = P * 4;
        V32_FN(r1_4st16)(x, x, M); for (int i = 0; i < 16; i++) V32_FN(vmerge_up)(x + p * i, P);
        V32_FN(r2_4st16)(x, tmp, M);
        for (int i = 0; i < 16; i++) V32_FN(vmerge_transpose)(tmp + p * i, x, P, M, P * i, down);
        return;
    }
#endif
    if (M >= 16 && mod3 == 1) {
        long long H = M >> 1, h = H * 4;
        V32_FN(r1_1st2)(x, x, M); V32_FN(vmerge_up)(x, H); V32_FN(vmerge_up)(x + h, H);
        V32_FN(r2_1st2)(x, tmp, M);
        V32_FN(vmerge_transpose)(tmp, x, H, M, 0, down);
        V32_FN(vmerge_transpose)(tmp + h, x, H, M, H, down);
        return;
    }
    if (M >= 32 && mod3 == 2) {
        long long Q = M >> 2, q = Q * 4;
        V32_FN(r1_2st4)(x, x, M); for (int i = 0; i < 4; i++) V32_FN(vmerge_up)(x + q * i, Q);
        V32_FN(r2_2st4)(x, tmp, M);
        for (int i = 0; i < 4; i++) V32_FN(vmerge_transpose)(tmp + q * i, x, Q, M, Q * i, down);
        return;
    }
#ifdef V32_REGS_32
    if (M >= 64) {
        long long P = M >> 3, p = P * 4;
        V32_FN(r1_3st8)(x, x, M); for (int i = 0; i < 8; i++) V32_FN(vmerge_up)(x + p * i, P);
        V32_FN(r2_3st8)(x, tmp, M);
        for (int i = 0; i < 8; i++) V32_FN(vmerge_transpose)(tmp + p * i, x, P, M, P * i, down);
        return;
    }
#endif
    for (long long k = 0; k < (M >> 1); k++) {
        V32_VEC vk = V32_LOAD(x + 4 * k), vm = V32_LOAD(x + 4 * (M - 1 - k));
        V32_FN(r1)(&vk, &vm);
        V32_STORE(x + 4 * k, vk); V32_STORE(x + 4 * (M - 1 - k), vm);
    }
    V32_FN(vmerge_up)(x, M);
    for (long long k = 0; k < (M >> 1); k++) {
        V32_VEC vk = V32_LOAD(x + 4 * k), vm = V32_LOAD(x + 4 * (M - 1 - k));
        V32_FN(r2)(&vk, &vm);
        V32_STORE(tmp + 4 * k, vk); V32_STORE(tmp + 4 * (M - 1 - k), vm);
    }
    V32_FN(vmerge_transpose)(tmp, x, M, M, 0, down);
}

TTSORT_NOINLINE static void V32_FN(vpm_leaf_small)(V32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 V32_TY tmp[512];
    V32_FN(vpm_finish_buf)(x, tmp, n >> 2, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
TTSORT_NOINLINE static void V32_FN(vpm_leaf_small_3x)(V32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 V32_TY tmp[384];
    V32_FN(vpm_finish_buf_3x)(x, tmp, n >> 2, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 4096
TTSORT_NOINLINE static void V32_FN(vpm_leaf_med_3x)(V32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 V32_TY tmp[768];
    V32_FN(vpm_finish_buf_3x)(x, tmp, n >> 2, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
#if TTSORT_MAX_STACK_BYTES >= 16384
TTSORT_NOINLINE static void V32_FN(vpm_leaf_l1)(V32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 V32_TY tmp[4096];
    V32_FN(vpm_finish_buf)(x, tmp, n >> 2, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
TTSORT_NOINLINE static void V32_FN(vpm_leaf_l1_3x)(V32_TY *x, long long n, int down) {
    TTSORT_ALIGN64 V32_TY tmp[3072];
    V32_FN(vpm_finish_buf_3x)(x, tmp, n >> 2, down);
    ttsort_secure_zero(tmp, (size_t)n * sizeof *tmp);
}
#endif
static int V32_FN(vpm_sort_3pow2)(V32_TY *x, long long n, int down) {
#ifdef V32_REGS_32
    if (n == 96) { V32_FN(sort_96)(x, down); return 1; }
#endif
    if (n < 192) return 0;
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (n <= 384) { V32_FN(vpm_leaf_small_3x)(x, n, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n <= 768) { V32_FN(vpm_leaf_med_3x)(x, n, down); return 1; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 16384
    if (n <= 3072) { V32_FN(vpm_leaf_l1_3x)(x, n, down); return 1; }
#endif
    (void)x; (void)down;
    return 0;
}

static void V32_FN(V_pow2)(V32_TY *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2)  { if (!down) V32_SMM(x[0], x[1]); else V32_SMM(x[1], x[0]); return; }
    if (n == 4)  { V32_VEC v = V32_FN(V_4_reg)(V32_LOAD(x)); if (down) v = V32_REV4(v); V32_STORE(x, v); return; }
    if (n == 8)  { V32_FN(V_8)(x, down); return; }
    if (n == 16) { V32_FN(V_16)(x, down); return; }
    if (n == 32) { V32_FN(V_32)(x, down); return; }
#ifdef V32_REGS_32
    if (n == 64) { V32_FN(V_64)(x, down); return; }
    if (n == 128) { V32_FN(V_128)(x, down); return; }
    if (n == 256) {
        V32_FN(2stage_4)(x, 64, down);
        for (int i = 0; i < 4; i++) V32_FN(V_64)(x + 64 * i, down);
        return;
    }
#else
    if (n == 64) {
        V32_VEC v0 = V32_LOAD(x + 0),  t = V32_LOAD(x + 32);
        if (!down) { V32_MM(v0, t); } else { V32_MM(t, v0); } V32_STORE(x + 32, t);
        V32_VEC v1 = V32_LOAD(x + 4);  t = V32_LOAD(x + 36);
        if (!down) { V32_MM(v1, t); } else { V32_MM(t, v1); } V32_STORE(x + 36, t);
        V32_VEC v2 = V32_LOAD(x + 8);  t = V32_LOAD(x + 40);
        if (!down) { V32_MM(v2, t); } else { V32_MM(t, v2); } V32_STORE(x + 40, t);
        V32_VEC v3 = V32_LOAD(x + 12); t = V32_LOAD(x + 44);
        if (!down) { V32_MM(v3, t); } else { V32_MM(t, v3); } V32_STORE(x + 44, t);
        V32_VEC v4 = V32_LOAD(x + 16); t = V32_LOAD(x + 48);
        if (!down) { V32_MM(v4, t); } else { V32_MM(t, v4); } V32_STORE(x + 48, t);
        V32_VEC v5 = V32_LOAD(x + 20); t = V32_LOAD(x + 52);
        if (!down) { V32_MM(v5, t); } else { V32_MM(t, v5); } V32_STORE(x + 52, t);
        V32_VEC v6 = V32_LOAD(x + 24); t = V32_LOAD(x + 56);
        if (!down) { V32_MM(v6, t); } else { V32_MM(t, v6); } V32_STORE(x + 56, t);
        V32_VEC v7 = V32_LOAD(x + 28); t = V32_LOAD(x + 60);
        if (!down) { V32_MM(v7, t); } else { V32_MM(t, v7); } V32_STORE(x + 60, t);
        if (!down) {
            V32_MM(v0, v4); V32_MM(v1, v5); V32_MM(v2, v6); V32_MM(v3, v7);
            V32_MM(v0, v2); V32_MM(v1, v3); V32_MM(v4, v6); V32_MM(v5, v7);
            V32_MM(v0, v1); V32_MM(v2, v3); V32_MM(v4, v5); V32_MM(v6, v7);
            V32_V_FINISH_PAIR(v0, v1, 0); V32_V_FINISH_PAIR(v2, v3, 0);
            V32_V_FINISH_PAIR(v4, v5, 0); V32_V_FINISH_PAIR(v6, v7, 0);
        } else {
            V32_MM(v4, v0); V32_MM(v5, v1); V32_MM(v6, v2); V32_MM(v7, v3);
            V32_MM(v2, v0); V32_MM(v3, v1); V32_MM(v6, v4); V32_MM(v7, v5);
            V32_MM(v1, v0); V32_MM(v3, v2); V32_MM(v5, v4); V32_MM(v7, v6);
            V32_V_FINISH_PAIR(v0, v1, 1); V32_V_FINISH_PAIR(v2, v3, 1);
            V32_V_FINISH_PAIR(v4, v5, 1); V32_V_FINISH_PAIR(v6, v7, 1);
        }
        V32_STORE(x + 0,  v0); V32_STORE(x + 4,  v1);
        V32_STORE(x + 8,  v2); V32_STORE(x + 12, v3);
        V32_STORE(x + 16, v4); V32_STORE(x + 20, v5);
        V32_STORE(x + 24, v6); V32_STORE(x + 28, v7);
        V32_FN(V_32)(x + 32, down);
        return;
    }
    if (n == 128) {
        V32_FN(2stage_4)(x, 32, down);
        for (int i = 0; i < 4; i++) V32_FN(V_32)(x + 32 * i, down);
        return;
    }
#endif
    if (n >= 32768) {
        long long p = n >> 2;
        V32_FN(2stage_4)(x, p, down);
        for (int i = 0; i < 4; i++) V32_FN(V_pow2)(x + p * i, p, down);
        return;
    }
    long long p = n >> 3;
    if (!down) V32_FN(3stage_8_up)(x, p, p); else V32_FN(3stage_8_down)(x, p);
    for (int i = 0; i < 8; i++) V32_FN(V_pow2)(x + p * i, p, down);
}

static void V32_FN(sort_pow2)(V32_TY *x, long long n, int down) {
    if (n <= 1) return;
    if (n == 2)  { if (!down) V32_SMM(x[0], x[1]); else V32_SMM(x[1], x[0]); return; }
    if (n == 4)  { V32_VEC v = V32_FN(sort_4_reg)(V32_LOAD(x)); if (down) v = V32_REV4(v); V32_STORE(x, v); return; }
    if (n == 8)  { V32_FN(sort_8)(x, down); return; }
    if (n == 16) { V32_FN(sort_16)(x, down); return; }
#ifdef V32_REGS_32
    if (n == 32) { V32_FN(sort_32)(x, down); return; }
    if (n == 64) { V32_FN(sort_64)(x, down); return; }
    if (n == 128) {
        V32_FN(sort_64)(x, !down);
        V32_FN(sort_64)(x + 64, down);
        V32_FN(V_pow2)(x, 128, down);
        return;
    }
#elif defined(V32_SPLIT_EO)
    if (n == 32) { V32_FN(sort_32)(x, down); return; }
    if (n == 64) { V32_FN(sort_64)(x, down); return; }
#else
    if (n == 32) {
        V32_FN(sort_16)(x, !down);
        V32_FN(sort_16)(x + 16, down);
        V32_FN(V_32)(x, down);
        return;
    }
#endif
#if TTSORT_MAX_STACK_BYTES >= 2048
    if (n <= 512) { V32_FN(vpm_leaf_small)(x, n, down); return; }
#endif
#if TTSORT_MAX_STACK_BYTES >= 16384
    if (n <= 4096) { V32_FN(vpm_leaf_l1)(x, n, down); return; }
#endif
    long long h = n >> 1;
    V32_FN(sort_pow2)(x, h, !down);
    V32_FN(sort_pow2)(x + h, h, down);
    V32_FN(V_pow2)(x, n, down);
}

#if TTSORT_MAX_STACK_BYTES >= 4096
static inline void V32_FN(pad_in)(V32_TY *buf, const V32_TY *x, long long n, long long cap) {
    V32_VEC inf = V32_SET1(V32_INF);
    long long k = n & ~3LL;
    for (long long i = 0; i < k; i += 4) V32_STORE(buf + i, V32_LOAD(x + i));
    if (k < n) {
        V32_STORE(buf + k, V32_TAIL_LOAD(x + k, n - k));
        k += 4;
    }
    for (long long i = k; i < cap; i += 4) V32_STORE(buf + i, inf);
}

static inline void V32_FN(pad_out)(V32_TY *x, const V32_TY *buf, long long n) {
    for (long long i = 0; i + 4 < n; i += 4) V32_STORE(x + i, V32_LOAD(buf + i));
    V32_STORE(x + n - 4, V32_LOAD(buf + n - 4));
}

TTSORT_NOINLINE static void V32_FN(sort_pad)(V32_TY *x, long long n, long long cap) {
    TTSORT_ALIGN64 V32_TY buf[1024];
    V32_FN(pad_in)(buf, x, n, cap);
    if (ttsort_is_3pow2(cap)) (void)V32_FN(vpm_sort_3pow2)(buf, cap, 0);
    else                      V32_FN(sort_pow2)(buf, cap, 0);
    V32_FN(pad_out)(x, buf, n);
    ttsort_secure_zero(buf, (size_t)cap * sizeof *buf);
}
#endif

#define PUB_PFX           V32_PFX
#define PUB_B             V32_B
#define PUB_BITS          32
#define PUB_VEC           V32_VEC
#define PUB_LANES         4
#define PUB_LOAD          V32_LOAD
#define PUB_STORE         V32_STORE
#define PUB_SET1          V32_SET1
#define PUB_XOR           V32_XOR
#ifdef V32_NATIVE_UINT
#define PUB_NATIVE_UINT   1
#else
#define PUB_SKIP_UINT     1
#ifdef TTSORT_SUPERCOP_ONLY
#define PUB_SKIP_FLOAT    1
#else
#define PUB_FLOAT_FLIP    V32_FLOAT_FLIP
#endif
#endif
#define PUB_DOWN_POW2_MIN 4
#define PUB_Q_INIT        4
#define PUB_3Q2_MIN_Q     16
#define PUB_3Q4_MIN_N     512
#define PUB_SORT_POW2     V32_FN(sort_pow2)
#define PUB_SORT_3POW2    V32_FN(vpm_sort_3pow2)
#define PUB_V_POW2        V32_FN(V_pow2)
#define PUB_3STAGE_6_UP   V32_FN(3stage_6_up)
#define PUB_3STAGE_6_DOWN V32_FN(3stage_6_down)
#define PUB_V_SORT        V32_FN(V_sort)
#define PUB_REVERSE       V32_FN(reverse)
#include "ttsort_pub_sort.inc"

void V32_PUB_SORT(V32_TY *x, long long n) {
    if (n <= 1) return;
    if (!(n & (n - 1))) {
        switch (n) {
            case 2: V32_SORT_SMALL(x, 2); return;
            case 4: V32_STORE(x, V32_FN(sort_4_reg)(V32_LOAD(x))); return;
            case 8: V32_FN(sort_8)(x, 0); return;
            case 16: V32_FN(sort_16)(x, 0); return;
#ifdef V32_REGS_32
            case 32: V32_FN(sort_32)(x, 0); return;
            case 64: V32_FN(sort_64)(x, 0); return;
#elif defined(V32_SPLIT_EO)
            case 32: V32_FN(sort_32)(x, 0); return;
            case 64: V32_FN(sort_64)(x, 0); return;
#endif
            default: V32_FN(sort_pow2)(x, n, 0); return;
        }
    }
    if (n <= 7) { V32_SORT_SMALL(x, n); return; }
    if (n < 16) { V32_FN(sort_8to16)(x, n); return; }
#ifdef V32_REGS_32
    if (n < 32) { V32_FN(sort_16to32)(x, n); return; }
    if (n >= 48 && n < 64) { V32_FN(sort_32to64)(x, n); return; }
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n >= 193 && n < 256) { V32_FN(sort_pad)(x, n, 256); return; }
    if (n >= 353 && n < 384) { V32_FN(sort_pad)(x, n, 384); return; }
    if (n >= 385 && n < 512) { V32_FN(sort_pad)(x, n, 512); return; }
    if (n >= 689 && n < 768) { V32_FN(sort_pad)(x, n, 768); return; }
    if (n >= 769 && n < 1024){ V32_FN(sort_pad)(x, n, 1024); return; }
#endif
#else
#if TTSORT_MAX_STACK_BYTES >= 4096
    if (n < 32)              { V32_FN(sort_pad)(x, n, 32); return; }
    if (n >= 48 && n < 64)   { V32_FN(sort_pad)(x, n, 64); return; }
    if (n >= 97 && n < 128)  { V32_FN(sort_pad)(x, n, 128); return; }
    if (n >= 193 && n < 256) { V32_FN(sort_pad)(x, n, 256); return; }
    if (n >= 353 && n < 384) { V32_FN(sort_pad)(x, n, 384); return; }
    if (n >= 385 && n < 512) { V32_FN(sort_pad)(x, n, 512); return; }
    if (n >= 689 && n < 768) { V32_FN(sort_pad)(x, n, 768); return; }
    if (n >= 769 && n < 1024){ V32_FN(sort_pad)(x, n, 1024); return; }
#endif
#endif
    V32_FN(sort_tail)(x, n);
}

#undef V32_CAT2
#undef V32_CAT
#undef V32_FN
#undef V32_PUB
#undef V32_PUB_SORT
#undef V32_SMM
#undef V32_BARRIER
#undef V32_V_FINISH_PAIR
#undef V32_FINISH4_STORE
#undef V32_TRANSPOSE4
#ifdef V32_STORE4
#undef V32_STORE4
#endif
#undef V32_PFX
#undef V32_B
#undef V32_TY
#undef V32_VEC
#undef V32_LOAD
#undef V32_STORE
#undef V32_SET1
#undef V32_XOR
#undef V32_NOT
#undef V32_MM
#undef V32_INF
#undef V32_SCALAR_MM
#undef V32_SORT_SMALL
#undef V32_REV4
#undef V32_SWAP_PAIRS
#undef V32_SWAP_HALVES
#undef V32_TRN1
#undef V32_TRN2
#undef V32_ZIP1
#undef V32_ZIP2
#undef V32_ZIP1_64
#undef V32_ZIP2_64
#undef V32_TAIL_LOAD
#undef V32_TAIL_STORE
#undef V32_LOAD_TAIL
#undef V32_STORE_TAIL
#ifdef V32_SPLIT_EO
#undef V32_SPLIT_EO
#endif
#ifdef V32_R1
#undef V32_R1
#endif
#ifdef V32_R2
#undef V32_R2
#endif
#ifdef V32_EXT
#undef V32_EXT
#endif
#ifdef V32_GET_LANE
#undef V32_GET_LANE
#endif
#ifdef V32_SET_LANE
#undef V32_SET_LANE
#endif
#ifdef V32_REGS_32
#undef V32_REGS_32
#endif
#ifdef V32_NATIVE_UINT
#undef V32_NATIVE_UINT
#endif
#ifdef V32_FLOAT_FLIP
#undef V32_FLOAT_FLIP
#endif
#undef VPM_PFX
#undef VPM_TY
#undef VPM_VEC
#undef VPM_LOAD
#undef VPM_STORE
#undef VPM_MM
#undef VPM_REV
#undef VPM_LANES
#ifdef VPM_REGS_32
#undef VPM_REGS_32
#endif
#ifdef VPM_REVERSE_ONLY
#undef VPM_REVERSE_ONLY
#endif
#undef LM_PFX
#undef LM_TY
#undef LM_VEC
#undef LM_LOAD
#undef LM_STORE
#undef LM_MM
#undef LM_SCALAR_MM
#undef LM_TAIL_LOAD
#undef LM_TAIL_STORE
#undef LM_LANES
#undef LM_MIN_Q
#undef LM_SMALL_V_DECLS
#undef LM_SMALL_V_HOOK
