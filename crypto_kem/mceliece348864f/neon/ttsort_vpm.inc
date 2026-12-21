/*
 * Shared VPM-Sort vertical core, column merger, and vector reversal template.
 * Define VPM_PFX, VPM_TY, VPM_VEC, VPM_LOAD, VPM_STORE, VPM_MM, VPM_REV, VPM_LANES
 * before including this file. Optionally define:
 * - VPM_CUSTOM_VS16 to supply a custom vs16
 * - VPM_REGS_32 on 32-register targets (AVX-512, NEON) for 16-register in-reg vs16
 * - VPM_ENABLE_BLOCKED_F4 to enable s-outer L1-blocked vf4_4_blk for large strides
 */
#define VPM_CAT2(a, b) a##_##b
#define VPM_CAT(a, b)  VPM_CAT2(a, b)
#define VPM_FN(name)   VPM_CAT(VPM_PFX, name)
#ifndef VPM_MM2
#define VPM_MM2(a0, b0, a1, b1) do { VPM_MM((a0), (b0)); VPM_MM((a1), (b1)); } while (0)
#endif
#ifndef VPM_MM4
#define VPM_MM4(a0, b0, a1, b1, a2, b2, a3, b3) do { \
    VPM_MM2((a0), (b0), (a1), (b1)); \
    VPM_MM2((a2), (b2), (a3), (b3)); \
} while (0)
#endif
#if defined(__GNUC__) || defined(__clang__)
#define VPM_BARRIER() __asm__ volatile("" ::: "memory")
#define VPM_HIDE_PTR(p) __asm__("" : "+r"(p))
#else
#define VPM_BARRIER() ((void)0)
#define VPM_HIDE_PTR(p) ((void)(p))
#endif

#ifndef VPM_REVERSE_ONLY
#ifndef VPM_VS16_ONLY
/* Depth-4, 7-register streaming 4-way periodic merge (lags [0,1,0,1,0,1,0,1]). */
TTSORT_NOINLINE static void VPM_FN(vf4_4_reg)(VPM_TY *x, long long R, long long stride) {
    long long S = stride * VPM_LANES;
    long long S2 = S + S, S4 = S2 + S2, S5 = S4 + S, S8 = S4 + S4;
    for (long long t = 0; t < S; t += VPM_LANES) {
        VPM_TY *p = x + t;
        VPM_HIDE_PTR(p);
        VPM_VEC r1 = VPM_LOAD(p + S);
        VPM_VEC r2 = VPM_LOAD(p + S2), r4 = VPM_LOAD(p + S4);
        VPM_VEC r5 = VPM_LOAD(p + S5), r8 = VPM_LOAD(p + S8);
        /* Prologue (s = 0): row 0 is untouched. */
        VPM_MM(r2, r8);
        VPM_MM(r1, r4);
        VPM_MM(r2, r4);
        VPM_MM(r1, r2);
        VPM_STORE(p + S, r1);
        VPM_STORE(p + S2, r2);
        /* Carry state into s = 1: r0=[4], r4=[8], r1=[5]. */
        VPM_VEC r0 = r4; r4 = r8; r1 = r5;
        VPM_TY *q = p + S4;
        for (long long s = 1; s <= R - 3; s++, q += S4) {
            VPM_HIDE_PTR(q);
            VPM_VEC w8  = VPM_LOAD(q + S8);
            VPM_VEC w5  = VPM_LOAD(q + S5);
            VPM_VEC w2  = VPM_LOAD(q + S2);
            VPM_VEC wm1 = VPM_LOAD(q - S);
            VPM_MM2(w2, w8, wm1, w5);
            VPM_MM2(r1, r4, wm1, w2);
            VPM_MM2(w2, r4, wm1, r1);
            VPM_MM2(r1, w2, wm1, r0);
            VPM_STORE(q - S, wm1);
            VPM_STORE(q,     r0);
            VPM_STORE(q + S, r1);
            VPM_STORE(q + S2, w2);
            r0 = r4; r4 = w8; r1 = w5;
        }
        /* Epilogue (s = R - 2). */
        {
            VPM_TY *q2 = p + (4 * (R - 2)) * S;
            VPM_HIDE_PTR(q2);
            VPM_VEC w5  = VPM_LOAD(q2 + S5);
            VPM_VEC w2  = VPM_LOAD(q2 + S2);
            VPM_VEC wm1 = VPM_LOAD(q2 - S);
            VPM_MM(wm1, w5);
            VPM_MM(r1, r4);  VPM_MM(wm1, w2);
            VPM_MM(w2, r4);  VPM_MM(wm1, r1);
            VPM_MM(r1, w2);  VPM_MM(wm1, r0);
            VPM_STORE(q2 - S, wm1);
            VPM_STORE(q2,     r0);
            VPM_STORE(q2 + S, r1);
            VPM_STORE(q2 + S2, w2);
            r0 = r4; r1 = w5;
        }
        /* Epilogue (s = R - 1). */
        {
            VPM_TY *q3 = p + (4 * (R - 1)) * S;
            VPM_HIDE_PTR(q3);
            VPM_VEC w2  = VPM_LOAD(q3 + S2);
            VPM_VEC wm1 = VPM_LOAD(q3 - S);
            VPM_MM(wm1, w2);
            VPM_MM(wm1, r1);
            VPM_MM(r1, w2);  VPM_MM(wm1, r0);
            VPM_STORE(q3 - S, wm1);
            VPM_STORE(q3,     r0);
            VPM_STORE(q3 + S, r1);
            VPM_STORE(q3 + S2, w2);
        }
    }
}

/* L1-tiled (s-outer, t-inner) streaming 4-way merge when stride is large and
 * working set exceeds L1D (> 32 KiB); uses register-carried vf4_4_reg inside L1. */
#ifdef VPM_ENABLE_BLOCKED_F4
#ifndef VPM_BLK_MIN_STRIDE
#define VPM_BLK_MIN_STRIDE 16
#endif
TTSORT_NOINLINE static void VPM_FN(vf4_4_blk)(VPM_TY *x, long long R, long long stride) {
    long long W = (long long)(VPM_LANES);
    long long B = stride * W;
    if (stride < (VPM_BLK_MIN_STRIDE) || R * B <= (long long)(8192 / sizeof(VPM_TY))) {
        VPM_FN(vf4_4_reg)(x, R, stride);
        return;
    }
    long long B2 = B + B, B4 = B2 + B2, B5 = B4 + B, B8 = B4 + B4;
    long long max_tile = (long long)(2048 / sizeof(VPM_TY));
    long long tile = (B > max_tile) ? max_tile : B;
    for (long long t0 = 0; t0 < B; t0 += tile) {
        {
            VPM_TY *p = x + t0;
            VPM_HIDE_PTR(p);
            for (long long t = 0; t < tile; t += W) {
                VPM_VEC r1 = VPM_LOAD(p + B + t),  r2 = VPM_LOAD(p + B2 + t);
                VPM_VEC r4 = VPM_LOAD(p + B4 + t), r8 = VPM_LOAD(p + B8 + t);
                VPM_MM(r2, r8); VPM_MM(r1, r4); VPM_MM(r2, r4); VPM_MM(r1, r2);
                VPM_STORE(p + B + t, r1);  VPM_STORE(p + B2 + t, r2);
                VPM_STORE(p + B4 + t, r4); VPM_STORE(p + B8 + t, r8);
            }
        }
        for (long long s = 1; s <= R - 3; s++) {
            VPM_TY *q = x + (4 * s) * B + t0;
            VPM_HIDE_PTR(q);
            for (long long t = 0; t < tile; t += W) {
                VPM_VEC wm1 = VPM_LOAD(q - B + t),  r0 = VPM_LOAD(q + t);
                VPM_VEC r1  = VPM_LOAD(q + B + t),  w2 = VPM_LOAD(q + B2 + t);
                VPM_VEC r4  = VPM_LOAD(q + B4 + t), w5 = VPM_LOAD(q + B5 + t);
                VPM_VEC w8  = VPM_LOAD(q + B8 + t);
                VPM_MM2(w2, w8, wm1, w5);
                VPM_MM2(r1, r4, wm1, w2);
                VPM_MM2(w2, r4, wm1, r1);
                VPM_MM2(r1, w2, wm1, r0);
                VPM_STORE(q - B + t, wm1); VPM_STORE(q + t, r0);
                VPM_STORE(q + B + t, r1);  VPM_STORE(q + B2 + t, w2);
                VPM_STORE(q + B4 + t, r4); VPM_STORE(q + B5 + t, w5);
                VPM_STORE(q + B8 + t, w8);
            }
        }
        {
            VPM_TY *q = x + (4 * (R - 2)) * B + t0;
            VPM_HIDE_PTR(q);
            for (long long t = 0; t < tile; t += W) {
                VPM_VEC wm1 = VPM_LOAD(q - B + t),  r0 = VPM_LOAD(q + t);
                VPM_VEC r1  = VPM_LOAD(q + B + t),  w2 = VPM_LOAD(q + B2 + t);
                VPM_VEC r4  = VPM_LOAD(q + B4 + t), w5 = VPM_LOAD(q + B5 + t);
                VPM_MM(wm1, w5); VPM_MM(r1, r4); VPM_MM(wm1, w2);
                VPM_MM(w2, r4);  VPM_MM(wm1, r1); VPM_MM(r1, w2); VPM_MM(wm1, r0);
                VPM_STORE(q - B + t, wm1); VPM_STORE(q + t, r0);
                VPM_STORE(q + B + t, r1);  VPM_STORE(q + B2 + t, w2);
                VPM_STORE(q + B4 + t, r4); VPM_STORE(q + B5 + t, w5);
            }
        }
        {
            VPM_TY *q = x + (4 * (R - 1)) * B + t0;
            VPM_HIDE_PTR(q);
            for (long long t = 0; t < tile; t += W) {
                VPM_VEC wm1 = VPM_LOAD(q - B + t), r0 = VPM_LOAD(q + t);
                VPM_VEC r1  = VPM_LOAD(q + B + t), w2 = VPM_LOAD(q + B2 + t);
                VPM_MM(wm1, w2); VPM_MM(wm1, r1); VPM_MM(r1, w2); VPM_MM(wm1, r0);
                VPM_STORE(q - B + t, wm1); VPM_STORE(q + t, r0);
                VPM_STORE(q + B + t, r1);  VPM_STORE(q + B2 + t, w2);
            }
        }
    }
}
#endif

#ifdef VPM_EMIT_3X
/* Depth-2, 3-register streaming 2-way fixup for 4-way merge of even length (R = 6). */
TTSORT_NOINLINE static void VPM_FN(vf4_2_reg)(VPM_TY *x, long long R, long long stride) {
    long long S = stride * VPM_LANES;
    long long S2 = S + S, S4 = S2 + S2;
    for (long long t = 0; t < S; t += VPM_LANES) {
        VPM_TY *p = x + t;
        VPM_HIDE_PTR(p);
        VPM_VEC r1 = VPM_LOAD(p + S);
        VPM_VEC r2 = VPM_LOAD(p + S2);
        VPM_VEC r4 = VPM_LOAD(p + S4);
        VPM_MM(r1, r4);
        VPM_MM(r1, r2);
        VPM_STORE(p + S, r1);
        VPM_STORE(p + S2, r2);
        VPM_VEC c = r4;
        VPM_TY *q = p + S2;
        for (long long s = 1; s <= 2 * R - 3; s++, q += S2) {
            VPM_HIDE_PTR(q);
            VPM_VEC w1 = VPM_LOAD(q + S);
            VPM_VEC w4 = VPM_LOAD(q + S4);
            VPM_MM(w1, w4);
            VPM_MM(w1, c);
            VPM_STORE(q + S, w1);
            VPM_STORE(q + S2, c);
            c = w4;
        }
        {
            VPM_TY *qe = p + (4 * R - 4) * S;
            VPM_HIDE_PTR(qe);
            VPM_VEC w1 = VPM_LOAD(qe + S);
            VPM_MM(w1, c);
            VPM_STORE(qe + S, w1);
            VPM_STORE(qe + S2, c);
        }
    }
}

#ifdef VPM_ENABLE_BLOCKED_F4
TTSORT_NOINLINE static void VPM_FN(vf4_2_blk)(VPM_TY *x, long long R, long long stride) {
    long long W = (long long)(VPM_LANES);
    long long B = stride * W;
    if (stride < (VPM_BLK_MIN_STRIDE) || R * B <= (long long)(8192 / sizeof(VPM_TY))) {
        VPM_FN(vf4_2_reg)(x, R, stride);
        return;
    }
    long long B2 = B + B, B4 = B2 + B2;
    long long max_tile = (long long)(2048 / sizeof(VPM_TY));
    long long tile = (B > max_tile) ? max_tile : B;
    for (long long t0 = 0; t0 < B; t0 += tile) {
        {
            VPM_TY *p = x + t0;
            VPM_HIDE_PTR(p);
            for (long long t = 0; t < tile; t += W) {
                VPM_VEC r1 = VPM_LOAD(p + B + t), r2 = VPM_LOAD(p + B2 + t);
                VPM_VEC r4 = VPM_LOAD(p + B4 + t);
                VPM_MM(r1, r4); VPM_MM(r1, r2);
                VPM_STORE(p + B + t, r1); VPM_STORE(p + B2 + t, r2);
                VPM_STORE(p + B4 + t, r4);
            }
        }
        for (long long s = 1; s <= 2 * R - 3; s++) {
            VPM_TY *q = x + (2 * s) * B + t0;
            VPM_HIDE_PTR(q);
            for (long long t = 0; t < tile; t += W) {
                VPM_VEC w1 = VPM_LOAD(q + B + t), c = VPM_LOAD(q + B2 + t);
                VPM_VEC w4 = VPM_LOAD(q + B4 + t);
                VPM_MM(w1, w4); VPM_MM(w1, c);
                VPM_STORE(q + B + t, w1); VPM_STORE(q + B2 + t, c);
                VPM_STORE(q + B4 + t, w4);
            }
        }
        {
            VPM_TY *q = x + (4 * R - 4) * B + t0;
            VPM_HIDE_PTR(q);
            for (long long t = 0; t < tile; t += W) {
                VPM_VEC w1 = VPM_LOAD(q + B + t), c = VPM_LOAD(q + B2 + t);
                VPM_MM(w1, c);
                VPM_STORE(q + B + t, w1); VPM_STORE(q + B2 + t, c);
            }
        }
    }
}
#endif
#endif /* VPM_EMIT_3X */

TTSORT_NOINLINE static void VPM_FN(vm4_2)(VPM_TY *x, long long stride) {
    long long S = stride * VPM_LANES;
    for (long long t = 0; t < S; t += VPM_LANES) {
        VPM_TY *p = x + t;
        VPM_VEC v0 = VPM_LOAD(p + 0 * S), v1 = VPM_LOAD(p + 2 * S);
        VPM_VEC v2 = VPM_LOAD(p + 4 * S), v3 = VPM_LOAD(p + 6 * S);
        VPM_VEC v4 = VPM_LOAD(p + 1 * S), v5 = VPM_LOAD(p + 3 * S);
        VPM_VEC v6 = VPM_LOAD(p + 5 * S), v7 = VPM_LOAD(p + 7 * S);
        VPM_MM4(v0, v1, v2, v3, v4, v5, v6, v7);
        VPM_MM4(v0, v2, v1, v3, v4, v6, v5, v7);
        VPM_MM2(v1, v2, v5, v6);
        VPM_MM2(v2, v4, v3, v5);
        VPM_MM2(v1, v2, v3, v4); VPM_MM(v5, v6);
        VPM_STORE(p + 0 * S, v0); VPM_STORE(p + 1 * S, v1);
        VPM_STORE(p + 2 * S, v2); VPM_STORE(p + 3 * S, v3);
        VPM_STORE(p + 4 * S, v4); VPM_STORE(p + 5 * S, v5);
        VPM_STORE(p + 6 * S, v6); VPM_STORE(p + 7 * S, v7);
    }
}

#ifdef VPM_EMIT_3X
/* In-place 10-register M_4(3) column merge (27 compare-exchanges, depth 7). */
TTSORT_NOINLINE static void VPM_FN(vm4_3)(VPM_TY *x, long long stride) {
    long long S = stride * VPM_LANES;
    for (long long t = 0; t < S; t += VPM_LANES) {
        VPM_TY *p = x + t;
        VPM_VEC v0 = VPM_LOAD(p + 0 * S), v1 = VPM_LOAD(p + 3 * S);
        VPM_VEC v2 = VPM_LOAD(p + 6 * S), v3 = VPM_LOAD(p + 9 * S);
        VPM_MM(v0, v1); VPM_MM(v2, v3); VPM_MM(v0, v2); VPM_STORE(p + 0 * S, v0);
        VPM_MM(v1, v3); VPM_MM(v1, v2);
        VPM_VEC v4 = VPM_LOAD(p + 1 * S), v5 = VPM_LOAD(p + 4 * S);
        VPM_VEC v6 = VPM_LOAD(p + 7 * S), v7 = VPM_LOAD(p + 10 * S);
        VPM_MM(v4, v5); VPM_MM(v6, v7); VPM_MM(v4, v6); VPM_MM(v5, v7); VPM_MM(v5, v6);
        VPM_MM(v1, v4); VPM_STORE(p + 1 * S, v1);
        VPM_VEC v8 = VPM_LOAD(p + 2 * S), v9 = VPM_LOAD(p + 5 * S);
        VPM_VEC v10 = VPM_LOAD(p + 8 * S), v11 = VPM_LOAD(p + 11 * S);
        VPM_MM(v8, v9); VPM_MM(v10, v11); VPM_MM(v9, v11); VPM_STORE(p + 11 * S, v11);
        VPM_MM(v8, v10); VPM_MM(v9, v10);
        VPM_MM(v7, v10); VPM_STORE(p + 10 * S, v10);
        VPM_MM(v2, v8); VPM_MM(v3, v9);
        VPM_MM(v3, v8); VPM_MM(v2, v4); VPM_MM(v7, v9);
        VPM_MM(v3, v5); VPM_MM(v6, v8);
        VPM_MM(v3, v4); VPM_MM(v5, v6); VPM_MM(v7, v8);
        VPM_STORE(p + 2 * S, v2); VPM_STORE(p + 3 * S, v3);
        VPM_STORE(p + 4 * S, v4); VPM_STORE(p + 5 * S, v5);
        VPM_STORE(p + 6 * S, v6); VPM_STORE(p + 7 * S, v7);
        VPM_STORE(p + 8 * S, v8); VPM_STORE(p + 9 * S, v9);
    }
}
#endif /* VPM_EMIT_3X */

/* In-place 13-register M_4(4) column merge (41 compare-exchanges). */
TTSORT_NOINLINE static void VPM_FN(vm4_4)(VPM_TY *x, long long stride) {
    long long S = stride * VPM_LANES;
    for (long long t = 0; t < S; t += VPM_LANES) {
        VPM_TY *p = x + t;
        VPM_VEC r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12;
        r0 = VPM_LOAD(p + 0 * S); r1 = VPM_LOAD(p + 4 * S); VPM_MM(r0, r1);
        r2 = VPM_LOAD(p + 8 * S); r3 = VPM_LOAD(p + 12 * S); VPM_MM(r2, r3);
        VPM_MM(r0, r2); VPM_STORE(p + 0 * S, r0); VPM_MM(r1, r3); VPM_MM(r1, r2);
        r4 = VPM_LOAD(p + 1 * S); r5 = VPM_LOAD(p + 5 * S); VPM_MM(r4, r5);
        r6 = VPM_LOAD(p + 9 * S); r7 = VPM_LOAD(p + 13 * S); VPM_MM(r6, r7);
        VPM_MM(r4, r6); VPM_MM(r1, r4); VPM_STORE(p + 1 * S, r1);
        VPM_MM(r5, r7); VPM_MM(r5, r6);
        r8 = VPM_LOAD(p + 2 * S); r9 = VPM_LOAD(p + 6 * S); VPM_MM(r8, r9);
        r10 = VPM_LOAD(p + 10 * S); r11 = VPM_LOAD(p + 14 * S); VPM_MM(r10, r11);
        VPM_MM(r8, r10); VPM_MM(r9, r11); VPM_MM(r9, r10);
        VPM_MM(r2, r8); VPM_MM(r2, r4); VPM_STORE(p + 2 * S, r2); VPM_MM(r6, r9);
        r12 = VPM_LOAD(p + 3 * S); r0 = VPM_LOAD(p + 7 * S); VPM_MM(r12, r0);
        r1 = VPM_LOAD(p + 11 * S); r2 = VPM_LOAD(p + 15 * S); VPM_MM(r1, r2);
        VPM_MM(r0, r2); VPM_STORE(p + 15 * S, r2); VPM_MM(r12, r1);
        VPM_MM(r0, r1); VPM_MM(r11, r1); VPM_STORE(p + 14 * S, r1);
        VPM_MM(r3, r12); VPM_MM(r7, r0); VPM_MM(r11, r0); VPM_STORE(p + 13 * S, r0);
        VPM_MM(r3, r8); VPM_MM(r5, r12); VPM_MM(r7, r12); VPM_MM(r6, r8);
        VPM_MM(r8, r10); VPM_MM(r3, r5); VPM_MM(r3, r4);
        VPM_STORE(p + 3 * S, r3); VPM_STORE(p + 4 * S, r4);
        VPM_MM(r5, r6); VPM_STORE(p + 5 * S, r5); VPM_STORE(p + 6 * S, r6);
        VPM_MM(r7, r9); VPM_MM(r7, r8); VPM_STORE(p + 7 * S, r7); VPM_STORE(p + 8 * S, r8);
        VPM_MM(r10, r12); VPM_MM(r9, r10); VPM_STORE(p + 9 * S, r9); VPM_STORE(p + 10 * S, r10);
        VPM_MM(r11, r12); VPM_STORE(p + 11 * S, r11); VPM_STORE(p + 12 * S, r12);
    }
}

#ifdef VPM_EMIT_VS6
/* Optimal 6-vector sorting network (12 compare-exchanges, depth 5). */
#define VPM_VS6_BODY(L_INIT) do { \
    VPM_VEC v0 = L_INIT(x + 0 * VPM_LANES), v1 = L_INIT(x + 1 * VPM_LANES); \
    VPM_VEC v2 = L_INIT(x + 2 * VPM_LANES), v3 = L_INIT(x + 3 * VPM_LANES); \
    VPM_VEC v4 = L_INIT(x + 4 * VPM_LANES), v5 = L_INIT(x + 5 * VPM_LANES); \
    VPM_MM2(v0, v5, v1, v3); VPM_MM(v2, v4); \
    VPM_MM2(v1, v2, v3, v4); \
    VPM_MM2(v0, v3, v2, v5); \
    VPM_MM2(v0, v1, v2, v3); VPM_MM(v4, v5); \
    VPM_MM2(v1, v2, v3, v4); \
    VPM_STORE(x + 0 * VPM_LANES, v0); VPM_STORE(x + 1 * VPM_LANES, v1); \
    VPM_STORE(x + 2 * VPM_LANES, v2); VPM_STORE(x + 3 * VPM_LANES, v3); \
    VPM_STORE(x + 4 * VPM_LANES, v4); VPM_STORE(x + 5 * VPM_LANES, v5); \
} while (0)

TTSORT_NOINLINE static void VPM_FN(vs6)(VPM_TY *x) {
    VPM_VS6_BODY(VPM_LOAD);
}
#ifdef VPM_EMIT_XOR_IN
TTSORT_NOINLINE static void VPM_FN(vs6_xor)(VPM_TY *x) {
    VPM_VEC vpm_sign = VPM_SIGN_VEC;
    #define VPM_L_XOR(p) VPM_XOR(VPM_LOAD(p), vpm_sign)
    VPM_VS6_BODY(VPM_L_XOR);
    #undef VPM_L_XOR
}
#endif
#undef VPM_VS6_BODY
#endif /* VPM_EMIT_VS6 */

#ifdef VPM_EMIT_3X
/* Optimal 12-vector sorting network (39 compare-exchanges, 0 spills on 16-reg ISAs). */
#define VPM_VS12_BODY(L_INIT) do { \
    VPM_VEC v0 = L_INIT(x + 0 * VPM_LANES), v4 = L_INIT(x + 4 * VPM_LANES), v8 = L_INIT(x + 8 * VPM_LANES); \
    VPM_MM(v0, v8); VPM_MM(v0, v4); VPM_MM(v4, v8); \
    VPM_VEC v1 = L_INIT(x + 1 * VPM_LANES), v5 = L_INIT(x + 5 * VPM_LANES), v9 = L_INIT(x + 9 * VPM_LANES); \
    VPM_MM(v1, v9); VPM_MM(v1, v5); VPM_MM(v5, v9); \
    VPM_MM(v0, v1); VPM_MM(v4, v5); VPM_MM(v8, v9); \
    VPM_VEC v2 = L_INIT(x + 2 * VPM_LANES), v6 = L_INIT(x + 6 * VPM_LANES), v10 = L_INIT(x + 10 * VPM_LANES); \
    VPM_MM(v2, v10); VPM_MM(v2, v6); VPM_MM(v6, v10); \
    VPM_VEC v3 = L_INIT(x + 3 * VPM_LANES), v7 = L_INIT(x + 7 * VPM_LANES), v11 = L_INIT(x + 11 * VPM_LANES); \
    VPM_MM(v3, v11); VPM_MM(v3, v7); VPM_MM(v7, v11); \
    VPM_MM(v2, v3); VPM_MM(v0, v2); VPM_STORE(x + 0 * VPM_LANES, v0); \
    VPM_MM(v1, v3); VPM_MM(v1, v2); \
    VPM_MM(v6, v7); VPM_MM(v4, v6); VPM_MM(v5, v7); VPM_MM(v5, v6); \
    VPM_MM(v1, v4); VPM_STORE(x + 1 * VPM_LANES, v1); \
    VPM_MM(v10, v11); VPM_MM(v9, v11); VPM_STORE(x + 11 * VPM_LANES, v11); \
    VPM_MM(v8, v10); VPM_MM(v9, v10); \
    VPM_MM(v7, v10); VPM_STORE(x + 10 * VPM_LANES, v10); \
    VPM_MM(v2, v8); VPM_MM(v3, v9); \
    VPM_MM(v3, v8); VPM_MM(v2, v4); VPM_MM(v7, v9); \
    VPM_MM(v3, v5); VPM_MM(v6, v8); \
    VPM_MM(v3, v4); VPM_MM(v5, v6); VPM_MM(v7, v8); \
    VPM_STORE(x + 2 * VPM_LANES, v2); VPM_STORE(x + 3 * VPM_LANES, v3); \
    VPM_STORE(x + 4 * VPM_LANES, v4); VPM_STORE(x + 5 * VPM_LANES, v5); \
    VPM_STORE(x + 6 * VPM_LANES, v6); VPM_STORE(x + 7 * VPM_LANES, v7); \
    VPM_STORE(x + 8 * VPM_LANES, v8); VPM_STORE(x + 9 * VPM_LANES, v9); \
} while (0)

TTSORT_NOINLINE static void VPM_FN(vs12)(VPM_TY *x) {
    VPM_VS12_BODY(VPM_LOAD);
}
#ifdef VPM_EMIT_XOR_IN
TTSORT_NOINLINE static void VPM_FN(vs12_xor)(VPM_TY *x) {
    VPM_VEC vpm_sign = VPM_SIGN_VEC;
    #define VPM_L_XOR(p) VPM_XOR(VPM_LOAD(p), vpm_sign)
    VPM_VS12_BODY(VPM_L_XOR);
    #undef VPM_L_XOR
}
#endif
#undef VPM_VS12_BODY
#endif /* VPM_EMIT_3X */

#define VPM_VS8_BODY(L_INIT) do { \
    VPM_VEC v0 = L_INIT(x + 0 * VPM_LANES), v1 = L_INIT(x + 1 * VPM_LANES); \
    VPM_VEC v2 = L_INIT(x + 2 * VPM_LANES), v3 = L_INIT(x + 3 * VPM_LANES); \
    VPM_VEC v4 = L_INIT(x + 4 * VPM_LANES), v5 = L_INIT(x + 5 * VPM_LANES); \
    VPM_VEC v6 = L_INIT(x + 6 * VPM_LANES), v7 = L_INIT(x + 7 * VPM_LANES); \
    VPM_MM4(v0, v2, v1, v3, v4, v6, v5, v7); \
    VPM_MM4(v0, v4, v1, v5, v2, v6, v3, v7); \
    VPM_MM4(v0, v1, v2, v3, v4, v5, v6, v7); \
    VPM_MM2(v2, v4, v3, v5); VPM_MM2(v1, v4, v3, v6); \
    VPM_MM2(v1, v2, v3, v4); VPM_MM(v5, v6); \
    VPM_STORE(x + 0 * VPM_LANES, v0); VPM_STORE(x + 1 * VPM_LANES, v1); \
    VPM_STORE(x + 2 * VPM_LANES, v2); VPM_STORE(x + 3 * VPM_LANES, v3); \
    VPM_STORE(x + 4 * VPM_LANES, v4); VPM_STORE(x + 5 * VPM_LANES, v5); \
    VPM_STORE(x + 6 * VPM_LANES, v6); VPM_STORE(x + 7 * VPM_LANES, v7); \
} while (0)

TTSORT_NOINLINE static void VPM_FN(vs8)(VPM_TY *x) {
    VPM_VS8_BODY(VPM_LOAD);
}
#ifdef VPM_EMIT_XOR_IN
TTSORT_NOINLINE static void VPM_FN(vs8_xor)(VPM_TY *x) {
    VPM_VEC vpm_sign = VPM_SIGN_VEC;
    #define VPM_L_XOR(p) VPM_XOR(VPM_LOAD(p), vpm_sign)
    VPM_VS8_BODY(VPM_L_XOR);
    #undef VPM_L_XOR
}
#endif
#undef VPM_VS8_BODY
#endif /* !VPM_VS16_ONLY */

#ifdef __aarch64__
#define VPM_A64_BARRIER() VPM_BARRIER()
#else
#define VPM_A64_BARRIER() ((void)0)
#endif

#ifndef VPM_CUSTOM_VS16
#ifdef VPM_REGS_32
/* 16-register full-resident Sort_16 for 32-register targets. */
#define VPM_VS16_BODY(L_INIT) do { \
    VPM_VEC v0 = L_INIT(x + 0 * VPM_LANES), v1 = L_INIT(x + 1 * VPM_LANES); \
    VPM_VEC v2 = L_INIT(x + 2 * VPM_LANES), v3 = L_INIT(x + 3 * VPM_LANES); \
    VPM_VEC v4 = L_INIT(x + 4 * VPM_LANES), v5 = L_INIT(x + 5 * VPM_LANES); \
    VPM_VEC v6 = L_INIT(x + 6 * VPM_LANES), v7 = L_INIT(x + 7 * VPM_LANES); \
    VPM_VEC v8 = L_INIT(x + 8 * VPM_LANES), v9 = L_INIT(x + 9 * VPM_LANES); \
    VPM_VEC v10 = L_INIT(x + 10 * VPM_LANES), v11 = L_INIT(x + 11 * VPM_LANES); \
    VPM_VEC v12 = L_INIT(x + 12 * VPM_LANES), v13 = L_INIT(x + 13 * VPM_LANES); \
    VPM_VEC v14 = L_INIT(x + 14 * VPM_LANES), v15 = L_INIT(x + 15 * VPM_LANES); \
    VPM_MM(v0, v13); VPM_MM(v1, v12); VPM_MM(v2, v15); VPM_MM(v3, v14); VPM_A64_BARRIER(); \
    VPM_MM(v4, v8); VPM_MM(v5, v6); VPM_MM(v7, v11); VPM_MM(v9, v10); VPM_A64_BARRIER(); \
    VPM_MM(v0, v5); VPM_MM(v1, v7); VPM_MM(v2, v9); VPM_MM(v3, v4); VPM_A64_BARRIER(); \
    VPM_MM(v6, v13); VPM_MM(v8, v14); VPM_MM(v10, v15); VPM_MM(v11, v12); VPM_A64_BARRIER(); \
    VPM_MM(v0, v1); VPM_MM(v2, v3); VPM_MM(v4, v5); VPM_MM(v6, v8); VPM_A64_BARRIER(); \
    VPM_MM(v7, v9); VPM_MM(v10, v11); VPM_MM(v12, v13); VPM_MM(v14, v15); VPM_A64_BARRIER(); \
    VPM_MM(v0, v2); VPM_MM(v1, v3); VPM_MM(v4, v10); VPM_MM(v5, v11); VPM_A64_BARRIER(); \
    VPM_MM(v6, v7); VPM_MM(v8, v9); VPM_MM(v12, v14); VPM_MM(v13, v15); VPM_A64_BARRIER(); \
    VPM_MM(v1, v2); VPM_MM(v3, v12); VPM_MM(v4, v6); VPM_MM(v5, v7); VPM_A64_BARRIER(); \
    VPM_MM(v8, v10); VPM_MM(v9, v11); VPM_MM(v13, v14); VPM_MM(v1, v4); VPM_A64_BARRIER(); \
    VPM_MM(v2, v6); VPM_MM(v5, v8); VPM_MM(v7, v10); VPM_MM(v9, v13); VPM_A64_BARRIER(); \
    VPM_MM(v11, v14); VPM_MM(v2, v4); VPM_MM(v3, v6); VPM_MM(v9, v12); VPM_A64_BARRIER(); \
    VPM_MM(v11, v13); VPM_MM(v3, v5); VPM_MM(v6, v8); VPM_MM(v7, v9); VPM_A64_BARRIER(); \
    VPM_MM(v10, v12); VPM_MM(v3, v4); VPM_MM(v5, v6); VPM_MM(v7, v8); VPM_A64_BARRIER(); \
    VPM_MM(v9, v10); VPM_MM(v11, v12); VPM_MM(v6, v7); VPM_MM(v8, v9); VPM_A64_BARRIER(); \
    VPM_STORE(x + 0 * VPM_LANES, v0); VPM_STORE(x + 1 * VPM_LANES, v1); \
    VPM_STORE(x + 2 * VPM_LANES, v2); VPM_STORE(x + 3 * VPM_LANES, v3); \
    VPM_STORE(x + 4 * VPM_LANES, v4); VPM_STORE(x + 5 * VPM_LANES, v5); \
    VPM_STORE(x + 6 * VPM_LANES, v6); VPM_STORE(x + 7 * VPM_LANES, v7); \
    VPM_STORE(x + 8 * VPM_LANES, v8); VPM_STORE(x + 9 * VPM_LANES, v9); \
    VPM_STORE(x + 10 * VPM_LANES, v10); VPM_STORE(x + 11 * VPM_LANES, v11); \
    VPM_STORE(x + 12 * VPM_LANES, v12); VPM_STORE(x + 13 * VPM_LANES, v13); \
    VPM_STORE(x + 14 * VPM_LANES, v14); VPM_STORE(x + 15 * VPM_LANES, v15); \
} while (0)
#else
/* 12-register Sort_16 (60 compare-exchanges, 4 array-slot reloads). */
#define VPM_VS16_BODY(L_INIT) do { \
    VPM_VEC r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11; \
    r0 = L_INIT(x + 5 * VPM_LANES); r1 = L_INIT(x + 6 * VPM_LANES); VPM_MM(r0, r1); r2 = L_INIT(x + 9 * VPM_LANES); \
    r3 = L_INIT(x + 10 * VPM_LANES); VPM_MM(r2, r3); r4 = L_INIT(x + 1 * VPM_LANES); r5 = L_INIT(x + 12 * VPM_LANES); \
    VPM_MM(r4, r5); r6 = L_INIT(x + 3 * VPM_LANES); r7 = L_INIT(x + 14 * VPM_LANES); VPM_MM(r6, r7); \
    r8 = L_INIT(x + 7 * VPM_LANES); r9 = L_INIT(x + 11 * VPM_LANES); VPM_MM(r8, r9); VPM_MM(r4, r8); \
    VPM_MM(r9, r5); r10 = L_INIT(x + 2 * VPM_LANES); r11 = L_INIT(x + 15 * VPM_LANES); VPM_MM(r10, r11); \
    VPM_MM(r3, r11); VPM_MM(r3, r9); VPM_MM(r10, r2); VPM_MM(r8, r2); \
    VPM_STORE(x + 12 * VPM_LANES, r5); VPM_STORE(x + 7 * VPM_LANES, r8); VPM_BARRIER(); \
    r5 = L_INIT(x + 4 * VPM_LANES); r8 = L_INIT(x + 8 * VPM_LANES); \
    VPM_MM(r5, r8); VPM_MM(r6, r5); VPM_MM(r8, r7); VPM_MM(r7, r11); \
    VPM_MM(r10, r6); VPM_STORE(x + 14 * VPM_LANES, r7); VPM_STORE(x + 15 * VPM_LANES, r11); VPM_BARRIER(); \
    r7 = L_INIT(x + 0 * VPM_LANES); r11 = L_INIT(x + 13 * VPM_LANES); \
    VPM_MM(r7, r11); VPM_MM(r1, r11); VPM_MM(r7, r0); \
    VPM_MM(r5, r0); VPM_MM(r0, r9); VPM_MM(r1, r8); VPM_MM(r8, r2); \
    VPM_MM(r7, r4); VPM_MM(r7, r10); VPM_STORE(x + 0 * VPM_LANES, r7); VPM_BARRIER(); \
    VPM_MM(r5, r3); VPM_MM(r2, r9); r7 = VPM_LOAD(x + 7 * VPM_LANES); VPM_MM(r1, r7); VPM_MM(r5, r1); \
    VPM_MM(r0, r7); VPM_MM(r4, r6); VPM_MM(r4, r10); VPM_MM(r4, r5); \
    VPM_STORE(x + 1 * VPM_LANES, r4); VPM_MM(r10, r1); VPM_MM(r10, r5); VPM_STORE(x + 2 * VPM_LANES, r10); VPM_BARRIER(); \
    r4 = VPM_LOAD(x + 12 * VPM_LANES); VPM_MM(r4, r11); r10 = VPM_LOAD(x + 15 * VPM_LANES); VPM_MM(r11, r10); \
    VPM_STORE(x + 15 * VPM_LANES, r10); VPM_BARRIER(); \
    r10 = VPM_LOAD(x + 14 * VPM_LANES); VPM_MM(r4, r10); VPM_MM(r11, r10); \
    VPM_MM(r9, r10); VPM_STORE(x + 14 * VPM_LANES, r10); VPM_MM(r2, r11); VPM_MM(r9, r11); \
    VPM_STORE(x + 13 * VPM_LANES, r11); VPM_MM(r8, r3); VPM_MM(r7, r3); VPM_MM(r6, r4); \
    VPM_MM(r6, r1); VPM_MM(r2, r4); VPM_MM(r7, r2); VPM_MM(r3, r4); \
    VPM_MM(r9, r4); VPM_STORE(x + 11 * VPM_LANES, r9); VPM_STORE(x + 12 * VPM_LANES, r4); VPM_MM(r2, r3); \
    VPM_STORE(x + 10 * VPM_LANES, r3); VPM_MM(r0, r8); VPM_MM(r1, r8); VPM_MM(r6, r0); \
    VPM_MM(r6, r5); VPM_STORE(x + 3 * VPM_LANES, r6); VPM_STORE(x + 4 * VPM_LANES, r5); VPM_MM(r0, r1); \
    VPM_STORE(x + 5 * VPM_LANES, r0); VPM_MM(r7, r8); VPM_MM(r8, r2); VPM_STORE(x + 8 * VPM_LANES, r8); \
    VPM_STORE(x + 9 * VPM_LANES, r2); VPM_MM(r1, r7); VPM_STORE(x + 6 * VPM_LANES, r1); VPM_STORE(x + 7 * VPM_LANES, r7); \
} while (0)
#endif
TTSORT_UNUSED TTSORT_NOINLINE static void VPM_FN(vs16)(VPM_TY *x) {
    VPM_VS16_BODY(VPM_LOAD);
}
#ifdef VPM_EMIT_XOR_IN
TTSORT_NOINLINE static void VPM_FN(vs16_xor)(VPM_TY *x) {
    VPM_VEC vpm_sign = VPM_SIGN_VEC;
    #define VPM_L_XOR(p) VPM_XOR(VPM_LOAD(p), vpm_sign)
    VPM_VS16_BODY(VPM_L_XOR);
    #undef VPM_L_XOR
}
#endif
#undef VPM_VS16_BODY
#endif

#ifndef VPM_VS16_ONLY
static void VPM_FN(vpm_merge4)(VPM_TY *x, long long m, long long stride) {
    if (m == 2) { VPM_FN(vm4_2)(x, stride); return; }
#ifdef VPM_EMIT_3X
    if (m == 3) { VPM_FN(vm4_3)(x, stride); return; }
#endif
    if (m == 4) { VPM_FN(vm4_4)(x, stride); return; }
#ifdef VPM_EMIT_3X
    if (m == 6) {
        VPM_FN(vm4_3)(x, stride << 1);
#ifdef VPM_ENABLE_BLOCKED_F4
        VPM_FN(vf4_2_blk)(x, 6, stride);
#else
        VPM_FN(vf4_2_reg)(x, 6, stride);
#endif
        return;
    }
#endif
    VPM_FN(vpm_merge4)(x, m >> 2, stride << 2);
#ifdef VPM_ENABLE_BLOCKED_F4
    VPM_FN(vf4_4_blk)(x, m, stride);
#else
    VPM_FN(vf4_4_reg)(x, m, stride);
#endif
}

#ifdef VPM_EMIT_3X
/* Batcher 2-way odd-even merge of 6 + 6 sorted rows (17 compare-exchanges, 12 regs). */
TTSORT_NOINLINE static void VPM_FN(vm2_6)(VPM_TY *x, long long stride) {
    long long S = stride * VPM_LANES;
    for (long long t = 0; t < S; t += VPM_LANES) {
        VPM_TY *p = x + t;
        VPM_VEC v0 = VPM_LOAD(p + 0 * S), v2 = VPM_LOAD(p + 2 * S), v4 = VPM_LOAD(p + 4 * S);
        VPM_VEC v6 = VPM_LOAD(p + 6 * S), v8 = VPM_LOAD(p + 8 * S), v10 = VPM_LOAD(p + 10 * S);
        VPM_MM(v0, v6); VPM_STORE(p + 0 * S, v0);
        VPM_MM(v2, v8); VPM_MM(v4, v10); VPM_MM(v2, v6); VPM_MM(v4, v8); VPM_MM(v4, v6);
        VPM_VEC v1 = VPM_LOAD(p + 1 * S), v3 = VPM_LOAD(p + 3 * S), v5 = VPM_LOAD(p + 5 * S);
        VPM_VEC v7 = VPM_LOAD(p + 7 * S), v9 = VPM_LOAD(p + 9 * S), v11 = VPM_LOAD(p + 11 * S);
        VPM_MM(v1, v7); VPM_MM(v3, v9); VPM_MM(v5, v11); VPM_STORE(p + 11 * S, v11);
        VPM_MM(v3, v7); VPM_MM(v5, v9); VPM_MM(v5, v7);
        VPM_MM(v1, v2); VPM_MM(v3, v4); VPM_MM(v5, v6); VPM_MM(v7, v8); VPM_MM(v9, v10);
        VPM_STORE(p + 1 * S, v1); VPM_STORE(p + 2 * S, v2);
        VPM_STORE(p + 3 * S, v3); VPM_STORE(p + 4 * S, v4);
        VPM_STORE(p + 5 * S, v5); VPM_STORE(p + 6 * S, v6);
        VPM_STORE(p + 7 * S, v7); VPM_STORE(p + 8 * S, v8);
        VPM_STORE(p + 9 * S, v9); VPM_STORE(p + 10 * S, v10);
    }
}

/* Streaming 8-register Batcher 2-way mod-8 fixup (12 cmp per octet, 0 spills). */
TTSORT_NOINLINE static void VPM_FN(vf2_8_reg)(VPM_TY *x, long long R, long long stride) {
    long long S = stride * VPM_LANES;
    for (long long t = 0; t < S; t += VPM_LANES) {
        VPM_TY *p = x + t;
        VPM_HIDE_PTR(p);
        VPM_VEC c0 = VPM_LOAD(p + 0 * S), c1 = VPM_LOAD(p + 1 * S);
        VPM_VEC c2 = VPM_LOAD(p + 2 * S), c3 = VPM_LOAD(p + 3 * S);
        for (long long s = 0; s < 2 * R - 1; s++) {
            VPM_TY *q = p + (8 * s) * S;
            VPM_HIDE_PTR(q);
            VPM_VEC r4 = VPM_LOAD(q + 4 * S), r5 = VPM_LOAD(q + 5 * S);
            VPM_VEC n0 = VPM_LOAD(q + 8 * S), n1 = VPM_LOAD(q + 9 * S);
            VPM_MM(r4, n0); VPM_MM(r5, n1);
            VPM_MM(c2, r4); VPM_MM(c3, r5);
            VPM_MM(c1, c2);
            VPM_STORE(q + 0 * S, c0); VPM_STORE(q + 1 * S, c1); VPM_STORE(q + 2 * S, c2);
            VPM_MM(c3, r4);
            VPM_STORE(q + 3 * S, c3); VPM_STORE(q + 4 * S, r4);
            VPM_VEC r6 = VPM_LOAD(q + 6 * S), r7 = VPM_LOAD(q + 7 * S);
            VPM_VEC n2 = VPM_LOAD(q + 10 * S), n3 = VPM_LOAD(q + 11 * S);
            VPM_MM(r6, n2); VPM_MM(r7, n3);
            VPM_MM(r6, n0); VPM_MM(r7, n1);
            VPM_MM(r5, r6);
            VPM_STORE(q + 5 * S, r5); VPM_STORE(q + 6 * S, r6);
            VPM_MM(r7, n0);
            VPM_STORE(q + 7 * S, r7);
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        }
        {
            VPM_TY *q = p + (8 * (2 * R - 1)) * S;
            VPM_HIDE_PTR(q);
            VPM_VEC r4 = VPM_LOAD(q + 4 * S), r5 = VPM_LOAD(q + 5 * S);
            VPM_VEC r6 = VPM_LOAD(q + 6 * S);
            VPM_MM(c2, r4); VPM_MM(c3, r5);
            VPM_MM(c1, c2); VPM_MM(c3, r4); VPM_MM(r5, r6);
            VPM_STORE(q + 0 * S, c0); VPM_STORE(q + 1 * S, c1);
            VPM_STORE(q + 2 * S, c2); VPM_STORE(q + 3 * S, c3);
            VPM_STORE(q + 4 * S, r4); VPM_STORE(q + 5 * S, r5);
            VPM_STORE(q + 6 * S, r6);
        }
    }
}

#if defined(VPM_REGS_32) && !defined(VPM_NO_VM2_12)
/* 1-pass <=20-live-register Batcher 2-way merge of 12 + 12 sorted vectors (45 cmp).
 * Stores v0, v1, v2, v23 as soon as finalized so peak live regs stay <= 20
 * (zero Q-register spills on AAPCS64's 24 caller-saved Q regs across GCC & Clang). */
TTSORT_NOINLINE static void VPM_FN(vm2_12)(VPM_TY *x) {
    /* Mod-4 lane 0 (6 regs -> store v0 -> 5 live). */
    VPM_VEC v0  = VPM_LOAD(x + 0 * VPM_LANES),  v4  = VPM_LOAD(x + 4 * VPM_LANES);
    VPM_VEC v8  = VPM_LOAD(x + 8 * VPM_LANES),  v12 = VPM_LOAD(x + 12 * VPM_LANES);
    VPM_VEC v16 = VPM_LOAD(x + 16 * VPM_LANES), v20 = VPM_LOAD(x + 20 * VPM_LANES);
    VPM_MM(v0, v12); VPM_STORE(x + 0 * VPM_LANES, v0);
    VPM_MM(v4, v16); VPM_MM(v8, v20); VPM_MM(v4, v12); VPM_MM(v8, v16); VPM_MM(v8, v12);
    VPM_A64_BARRIER();
    /* Mod-4 lane 2 (11 live) + even mod-4->mod-2. */
    VPM_VEC v2  = VPM_LOAD(x + 2 * VPM_LANES),  v6  = VPM_LOAD(x + 6 * VPM_LANES);
    VPM_VEC v10 = VPM_LOAD(x + 10 * VPM_LANES), v14 = VPM_LOAD(x + 14 * VPM_LANES);
    VPM_VEC v18 = VPM_LOAD(x + 18 * VPM_LANES), v22 = VPM_LOAD(x + 22 * VPM_LANES);
    VPM_MM(v2, v14); VPM_MM(v6, v18); VPM_MM(v10, v22);
    VPM_MM(v6, v14); VPM_MM(v10, v18); VPM_MM(v10, v14);
    VPM_MM(v2, v4);  VPM_MM(v6, v8);  VPM_MM(v10, v12); VPM_MM(v14, v16); VPM_MM(v18, v20);
    VPM_A64_BARRIER();
    /* Mod-4 lane 1 (17 live -> store v1, v2 -> 15 live). */
    VPM_VEC v1  = VPM_LOAD(x + 1 * VPM_LANES),  v5  = VPM_LOAD(x + 5 * VPM_LANES);
    VPM_VEC v9  = VPM_LOAD(x + 9 * VPM_LANES),  v13 = VPM_LOAD(x + 13 * VPM_LANES);
    VPM_VEC v17 = VPM_LOAD(x + 17 * VPM_LANES), v21 = VPM_LOAD(x + 21 * VPM_LANES);
    VPM_MM(v1, v13); VPM_MM(v5, v17); VPM_MM(v9, v21);
    VPM_MM(v5, v13); VPM_MM(v9, v17); VPM_MM(v9, v13);
    VPM_MM(v1, v2);  VPM_STORE(x + 1 * VPM_LANES, v1); VPM_STORE(x + 2 * VPM_LANES, v2);
    VPM_A64_BARRIER();
    /* Mod-4 lane 3 (peak 20 live -> store v23 immediately). */
    VPM_VEC v3  = VPM_LOAD(x + 3 * VPM_LANES),  v7  = VPM_LOAD(x + 7 * VPM_LANES);
    VPM_VEC v11 = VPM_LOAD(x + 11 * VPM_LANES), v15 = VPM_LOAD(x + 15 * VPM_LANES);
    VPM_VEC v19 = VPM_LOAD(x + 19 * VPM_LANES), v23 = VPM_LOAD(x + 23 * VPM_LANES);
    VPM_MM(v11, v23); VPM_STORE(x + 23 * VPM_LANES, v23);
    VPM_A64_BARRIER();
    VPM_MM(v3, v15);  VPM_MM(v7, v19);
    VPM_MM(v7, v15);  VPM_MM(v11, v19); VPM_MM(v11, v15);
    VPM_A64_BARRIER();
    /* Odd mod-4->mod-2 + final mod-2->mod-1 with immediate stores. */
    VPM_MM(v3, v5);   VPM_MM(v3, v4);   VPM_STORE(x + 3 * VPM_LANES, v3);   VPM_STORE(x + 4 * VPM_LANES, v4);
    VPM_MM(v7, v9);   VPM_MM(v5, v6);   VPM_STORE(x + 5 * VPM_LANES, v5);   VPM_STORE(x + 6 * VPM_LANES, v6);
    VPM_MM(v7, v8);   VPM_STORE(x + 7 * VPM_LANES, v7);   VPM_STORE(x + 8 * VPM_LANES, v8);
    VPM_A64_BARRIER();
    VPM_MM(v11, v13); VPM_MM(v9, v10);  VPM_STORE(x + 9 * VPM_LANES, v9);   VPM_STORE(x + 10 * VPM_LANES, v10);
    VPM_MM(v11, v12); VPM_STORE(x + 11 * VPM_LANES, v11); VPM_STORE(x + 12 * VPM_LANES, v12);
    VPM_MM(v15, v17); VPM_MM(v13, v14); VPM_STORE(x + 13 * VPM_LANES, v13); VPM_STORE(x + 14 * VPM_LANES, v14);
    VPM_MM(v15, v16); VPM_STORE(x + 15 * VPM_LANES, v15); VPM_STORE(x + 16 * VPM_LANES, v16);
    VPM_MM(v19, v21); VPM_MM(v17, v18); VPM_STORE(x + 17 * VPM_LANES, v17); VPM_STORE(x + 18 * VPM_LANES, v18);
    VPM_MM(v19, v20); VPM_STORE(x + 19 * VPM_LANES, v19); VPM_STORE(x + 20 * VPM_LANES, v20);
    VPM_MM(v21, v22); VPM_STORE(x + 21 * VPM_LANES, v21); VPM_STORE(x + 22 * VPM_LANES, v22);
}
#endif
#endif /* VPM_EMIT_3X */

#if defined(VPM_EMIT_3X) && defined(VPM_REGS_32) && !defined(VPM_NO_VM2_12)
#define VPM_VSORT_24(VS12) \
    if (M == 24) { \
        VPM_FN(VS12)(x); \
        VPM_FN(VS12)(x + VPM_LANES * 12); \
        VPM_FN(vm2_12)(x); \
        return; \
    }
#else
#define VPM_VSORT_24(VS12)
#endif

#ifdef VPM_EMIT_3X
#define VPM_VSORT_12(VS12) if (M == 12) { VPM_FN(VS12)(x); return; }
#define VPM_VSORT_96(NAME) \
    if (M == 96) { \
        VPM_FN(NAME)(x, 48); \
        VPM_FN(NAME)(x + VPM_LANES * 48, 48); \
        VPM_FN(vm2_6)(x, 8); \
        VPM_FN(vf2_8_reg)(x, 6, 1); \
        return; \
    }
#else
#define VPM_VSORT_12(VS12)
#define VPM_VSORT_96(NAME)
#endif

#ifdef VPM_EMIT_VS6
#define VPM_VSORT_6(VS6) if (M == 6) { VPM_FN(VS6)(x); return; }
#else
#define VPM_VSORT_6(VS6)
#endif

#define DEF_VPM_VSORT(NAME, VS6, VS8, VS12, VS16) \
static void VPM_FN(NAME)(VPM_TY *x, long long M) { \
    VPM_VSORT_6(VS6) \
    if (M == 8)  { VPM_FN(VS8)(x); return; } \
    VPM_VSORT_12(VS12) \
    if (M == 16) { VPM_FN(VS16)(x); return; } \
    VPM_VSORT_24(VS12) \
    VPM_VSORT_96(NAME) \
    long long m = M >> 2; \
    VPM_FN(NAME)(x, m); \
    VPM_FN(NAME)(x + VPM_LANES * m, m); \
    VPM_FN(NAME)(x + 2 * VPM_LANES * m, m); \
    VPM_FN(NAME)(x + 3 * VPM_LANES * m, m); \
    VPM_FN(vpm_merge4)(x, m, 1); \
}

DEF_VPM_VSORT(vpm_vsort, vs6, vs8, vs12, vs16)
#ifdef VPM_EMIT_XOR_IN
DEF_VPM_VSORT(vpm_vsort_xor, vs6_xor, vs8_xor, vs12_xor, vs16_xor)
#endif
#undef DEF_VPM_VSORT
#undef VPM_VSORT_6
#undef VPM_VSORT_12
#undef VPM_VSORT_24
#undef VPM_VSORT_96

#ifndef VPM_NO_VMERGE
static void VPM_FN(vmerge_8)(VPM_TY *x) {
    VPM_VEC x0 = VPM_LOAD(x + 0 * VPM_LANES), x1 = VPM_LOAD(x + 1 * VPM_LANES);
    VPM_VEC x2 = VPM_LOAD(x + 2 * VPM_LANES), x3 = VPM_LOAD(x + 3 * VPM_LANES);
    VPM_VEC x4 = VPM_LOAD(x + 4 * VPM_LANES), x5 = VPM_LOAD(x + 5 * VPM_LANES);
    VPM_VEC x6 = VPM_LOAD(x + 6 * VPM_LANES), x7 = VPM_LOAD(x + 7 * VPM_LANES);
    VPM_MM4(x0, x4, x1, x5, x2, x6, x3, x7);
    VPM_MM4(x0, x2, x1, x3, x4, x6, x5, x7);
    VPM_MM4(x0, x1, x2, x3, x4, x5, x6, x7);
    VPM_STORE(x + 0 * VPM_LANES, x0); VPM_STORE(x + 1 * VPM_LANES, x1);
    VPM_STORE(x + 2 * VPM_LANES, x2); VPM_STORE(x + 3 * VPM_LANES, x3);
    VPM_STORE(x + 4 * VPM_LANES, x4); VPM_STORE(x + 5 * VPM_LANES, x5);
    VPM_STORE(x + 6 * VPM_LANES, x6); VPM_STORE(x + 7 * VPM_LANES, x7);
}

#ifdef VPM_REGS_32
/* 16-register full-resident V_16 vertical bitonic merge. */
TTSORT_NOINLINE static void VPM_FN(vmerge_16)(VPM_TY *x) {
    VPM_VEC x0 = VPM_LOAD(x + 0 * VPM_LANES),   x1 = VPM_LOAD(x + 1 * VPM_LANES);
    VPM_VEC x2 = VPM_LOAD(x + 2 * VPM_LANES),   x3 = VPM_LOAD(x + 3 * VPM_LANES);
    VPM_VEC x4 = VPM_LOAD(x + 4 * VPM_LANES),   x5 = VPM_LOAD(x + 5 * VPM_LANES);
    VPM_VEC x6 = VPM_LOAD(x + 6 * VPM_LANES),   x7 = VPM_LOAD(x + 7 * VPM_LANES);
    VPM_VEC x8 = VPM_LOAD(x + 8 * VPM_LANES),   x9 = VPM_LOAD(x + 9 * VPM_LANES);
    VPM_VEC x10 = VPM_LOAD(x + 10 * VPM_LANES), x11 = VPM_LOAD(x + 11 * VPM_LANES);
    VPM_VEC x12 = VPM_LOAD(x + 12 * VPM_LANES), x13 = VPM_LOAD(x + 13 * VPM_LANES);
    VPM_VEC x14 = VPM_LOAD(x + 14 * VPM_LANES), x15 = VPM_LOAD(x + 15 * VPM_LANES);
    VPM_MM(x0, x8);  VPM_MM(x1, x9);  VPM_MM(x2, x10); VPM_MM(x3, x11);
    VPM_MM(x4, x12); VPM_MM(x5, x13); VPM_MM(x6, x14); VPM_MM(x7, x15);
    VPM_MM(x0, x4);  VPM_MM(x1, x5);  VPM_MM(x2, x6);  VPM_MM(x3, x7);
    VPM_MM(x8, x12); VPM_MM(x9, x13); VPM_MM(x10, x14); VPM_MM(x11, x15);
    VPM_MM(x0, x2);  VPM_MM(x1, x3);  VPM_MM(x4, x6);  VPM_MM(x5, x7);
    VPM_MM(x8, x10); VPM_MM(x9, x11); VPM_MM(x12, x14); VPM_MM(x13, x15);
    VPM_MM(x0, x1);  VPM_MM(x2, x3);  VPM_MM(x4, x5);  VPM_MM(x6, x7);
    VPM_MM(x8, x9);  VPM_MM(x10, x11); VPM_MM(x12, x13); VPM_MM(x14, x15);
    VPM_STORE(x + 0 * VPM_LANES, x0);   VPM_STORE(x + 1 * VPM_LANES, x1);
    VPM_STORE(x + 2 * VPM_LANES, x2);   VPM_STORE(x + 3 * VPM_LANES, x3);
    VPM_STORE(x + 4 * VPM_LANES, x4);   VPM_STORE(x + 5 * VPM_LANES, x5);
    VPM_STORE(x + 6 * VPM_LANES, x6);   VPM_STORE(x + 7 * VPM_LANES, x7);
    VPM_STORE(x + 8 * VPM_LANES, x8);   VPM_STORE(x + 9 * VPM_LANES, x9);
    VPM_STORE(x + 10 * VPM_LANES, x10); VPM_STORE(x + 11 * VPM_LANES, x11);
    VPM_STORE(x + 12 * VPM_LANES, x12); VPM_STORE(x + 13 * VPM_LANES, x13);
    VPM_STORE(x + 14 * VPM_LANES, x14); VPM_STORE(x + 15 * VPM_LANES, x15);
}
#elif defined(VPM_EMIT_VMERGE_16)
/* Fused 9-register zero-spill V_16 vertical bitonic merge (halves first-half memory traffic). */
TTSORT_NOINLINE static void VPM_FN(vmerge_16)(VPM_TY *x) {
    VPM_VEC x0 = VPM_LOAD(x + 0 * VPM_LANES), b = VPM_LOAD(x + 8 * VPM_LANES);
    VPM_MM(x0, b); VPM_STORE(x + 8 * VPM_LANES, b);
    VPM_VEC x1 = VPM_LOAD(x + 1 * VPM_LANES); b = VPM_LOAD(x + 9 * VPM_LANES);
    VPM_MM(x1, b); VPM_STORE(x + 9 * VPM_LANES, b);
    VPM_VEC x2 = VPM_LOAD(x + 2 * VPM_LANES); b = VPM_LOAD(x + 10 * VPM_LANES);
    VPM_MM(x2, b); VPM_STORE(x + 10 * VPM_LANES, b);
    VPM_VEC x3 = VPM_LOAD(x + 3 * VPM_LANES); b = VPM_LOAD(x + 11 * VPM_LANES);
    VPM_MM(x3, b); VPM_STORE(x + 11 * VPM_LANES, b);
    VPM_VEC x4 = VPM_LOAD(x + 4 * VPM_LANES); b = VPM_LOAD(x + 12 * VPM_LANES);
    VPM_MM(x4, b); VPM_STORE(x + 12 * VPM_LANES, b);
    VPM_VEC x5 = VPM_LOAD(x + 5 * VPM_LANES); b = VPM_LOAD(x + 13 * VPM_LANES);
    VPM_MM(x5, b); VPM_STORE(x + 13 * VPM_LANES, b);
    VPM_VEC x6 = VPM_LOAD(x + 6 * VPM_LANES); b = VPM_LOAD(x + 14 * VPM_LANES);
    VPM_MM(x6, b); VPM_STORE(x + 14 * VPM_LANES, b);
    VPM_VEC x7 = VPM_LOAD(x + 7 * VPM_LANES); b = VPM_LOAD(x + 15 * VPM_LANES);
    VPM_MM(x7, b); VPM_STORE(x + 15 * VPM_LANES, b);
    VPM_BARRIER();
    VPM_MM4(x0, x4, x1, x5, x2, x6, x3, x7);
    VPM_MM4(x0, x2, x1, x3, x4, x6, x5, x7);
    VPM_MM4(x0, x1, x2, x3, x4, x5, x6, x7);
    VPM_STORE(x + 0 * VPM_LANES, x0); VPM_STORE(x + 1 * VPM_LANES, x1);
    VPM_STORE(x + 2 * VPM_LANES, x2); VPM_STORE(x + 3 * VPM_LANES, x3);
    VPM_STORE(x + 4 * VPM_LANES, x4); VPM_STORE(x + 5 * VPM_LANES, x5);
    VPM_STORE(x + 6 * VPM_LANES, x6); VPM_STORE(x + 7 * VPM_LANES, x7);
    VPM_BARRIER();
    x0 = VPM_LOAD(x + 8 * VPM_LANES);  x1 = VPM_LOAD(x + 9 * VPM_LANES);
    x2 = VPM_LOAD(x + 10 * VPM_LANES); x3 = VPM_LOAD(x + 11 * VPM_LANES);
    x4 = VPM_LOAD(x + 12 * VPM_LANES); x5 = VPM_LOAD(x + 13 * VPM_LANES);
    x6 = VPM_LOAD(x + 14 * VPM_LANES); x7 = VPM_LOAD(x + 15 * VPM_LANES);
    VPM_MM4(x0, x4, x1, x5, x2, x6, x3, x7);
    VPM_MM4(x0, x2, x1, x3, x4, x6, x5, x7);
    VPM_MM4(x0, x1, x2, x3, x4, x5, x6, x7);
    VPM_STORE(x + 8 * VPM_LANES, x0);  VPM_STORE(x + 9 * VPM_LANES, x1);
    VPM_STORE(x + 10 * VPM_LANES, x2); VPM_STORE(x + 11 * VPM_LANES, x3);
    VPM_STORE(x + 12 * VPM_LANES, x4); VPM_STORE(x + 13 * VPM_LANES, x5);
    VPM_STORE(x + 14 * VPM_LANES, x6); VPM_STORE(x + 15 * VPM_LANES, x7);
}
#endif

static void VPM_FN(vmerge_up)(VPM_TY *x, long long M) {
    if (M == 8) { VPM_FN(vmerge_8)(x); return; }
#ifdef VPM_REGS_32
    if (M == 16) { VPM_FN(vmerge_16)(x); return; }
    if (M == 32) {
        long long S16 = 16 * (long long)(VPM_LANES);
        for (long long i = 0; i < S16; i += VPM_LANES) {
            VPM_VEC a = VPM_LOAD(x + i), b = VPM_LOAD(x + S16 + i);
            VPM_MM(a, b);
            VPM_STORE(x + i, a); VPM_STORE(x + S16 + i, b);
        }
        VPM_FN(vmerge_16)(x); VPM_FN(vmerge_16)(x + S16);
        return;
    }
    if (M == 64) {
        long long S16 = 16 * (long long)(VPM_LANES);
        for (long long i = 0; i < S16; i += VPM_LANES) {
            VPM_VEC a0 = VPM_LOAD(x + i),           a1 = VPM_LOAD(x + S16 + i);
            VPM_VEC a2 = VPM_LOAD(x + 2 * S16 + i), a3 = VPM_LOAD(x + 3 * S16 + i);
            VPM_MM2(a0, a2, a1, a3); VPM_MM2(a0, a1, a2, a3);
            VPM_STORE(x + i, a0);           VPM_STORE(x + S16 + i, a1);
            VPM_STORE(x + 2 * S16 + i, a2); VPM_STORE(x + 3 * S16 + i, a3);
        }
        for (int i = 0; i < 4; i++) VPM_FN(vmerge_16)(x + S16 * i);
        return;
    }
    if (M == 256) {
        /* 4-stage 16-way depth-first bitonic merge (16 KiB L1-resident, 16 ZMMs). */
        long long S16 = 16 * (long long)(VPM_LANES);
        for (long long i = 0; i < S16; i += VPM_LANES) {
            VPM_VEC x0 = VPM_LOAD(x + i),            x1 = VPM_LOAD(x + S16 + i);
            VPM_VEC x2 = VPM_LOAD(x + 2 * S16 + i),  x3 = VPM_LOAD(x + 3 * S16 + i);
            VPM_VEC x4 = VPM_LOAD(x + 4 * S16 + i),  x5 = VPM_LOAD(x + 5 * S16 + i);
            VPM_VEC x6 = VPM_LOAD(x + 6 * S16 + i),  x7 = VPM_LOAD(x + 7 * S16 + i);
            VPM_VEC x8 = VPM_LOAD(x + 8 * S16 + i),  x9 = VPM_LOAD(x + 9 * S16 + i);
            VPM_VEC x10 = VPM_LOAD(x + 10 * S16 + i), x11 = VPM_LOAD(x + 11 * S16 + i);
            VPM_VEC x12 = VPM_LOAD(x + 12 * S16 + i), x13 = VPM_LOAD(x + 13 * S16 + i);
            VPM_VEC x14 = VPM_LOAD(x + 14 * S16 + i), x15 = VPM_LOAD(x + 15 * S16 + i);
            VPM_MM(x0, x8);  VPM_MM(x1, x9);  VPM_MM(x2, x10); VPM_MM(x3, x11);
            VPM_MM(x4, x12); VPM_MM(x5, x13); VPM_MM(x6, x14); VPM_MM(x7, x15);
            VPM_MM(x0, x4);  VPM_MM(x1, x5);  VPM_MM(x2, x6);  VPM_MM(x3, x7);
            VPM_MM(x8, x12); VPM_MM(x9, x13); VPM_MM(x10, x14); VPM_MM(x11, x15);
            VPM_MM(x0, x2);  VPM_MM(x1, x3);  VPM_MM(x4, x6);  VPM_MM(x5, x7);
            VPM_MM(x8, x10); VPM_MM(x9, x11); VPM_MM(x12, x14); VPM_MM(x13, x15);
            VPM_MM(x0, x1);  VPM_MM(x2, x3);  VPM_MM(x4, x5);  VPM_MM(x6, x7);
            VPM_MM(x8, x9);  VPM_MM(x10, x11); VPM_MM(x12, x13); VPM_MM(x14, x15);
            VPM_STORE(x + i, x0);            VPM_STORE(x + S16 + i, x1);
            VPM_STORE(x + 2 * S16 + i, x2);  VPM_STORE(x + 3 * S16 + i, x3);
            VPM_STORE(x + 4 * S16 + i, x4);  VPM_STORE(x + 5 * S16 + i, x5);
            VPM_STORE(x + 6 * S16 + i, x6);  VPM_STORE(x + 7 * S16 + i, x7);
            VPM_STORE(x + 8 * S16 + i, x8);  VPM_STORE(x + 9 * S16 + i, x9);
            VPM_STORE(x + 10 * S16 + i, x10); VPM_STORE(x + 11 * S16 + i, x11);
            VPM_STORE(x + 12 * S16 + i, x12); VPM_STORE(x + 13 * S16 + i, x13);
            VPM_STORE(x + 14 * S16 + i, x14); VPM_STORE(x + 15 * S16 + i, x15);
        }
        for (int i = 0; i < 16; i++) VPM_FN(vmerge_16)(x + S16 * i);
        return;
    }
    if (M >= 1024) {
        /* 4-stream merge avoids 8-way L1d set aliasing when M*64B >= 64 KiB. */
        long long Q = M >> 2, q = Q * VPM_LANES;
        for (long long i = 0; i < q; i += VPM_LANES) {
            VPM_VEC a0 = VPM_LOAD(x + i),         a1 = VPM_LOAD(x + q + i);
            VPM_VEC a2 = VPM_LOAD(x + 2 * q + i), a3 = VPM_LOAD(x + 3 * q + i);
            VPM_MM2(a0, a2, a1, a3); VPM_MM2(a0, a1, a2, a3);
            VPM_STORE(x + i, a0);         VPM_STORE(x + q + i, a1);
            VPM_STORE(x + 2 * q + i, a2); VPM_STORE(x + 3 * q + i, a3);
        }
        for (int i = 0; i < 4; i++) VPM_FN(vmerge_up)(x + q * i, Q);
        return;
    }
#else
#ifdef VPM_EMIT_VMERGE_16
    if (M == 16) { VPM_FN(vmerge_16)(x); return; }
#else
    if (M == 16) {
        long long S8 = 8 * (long long)(VPM_LANES);
        for (long long i = 0; i < S8; i += VPM_LANES) {
            VPM_VEC a = VPM_LOAD(x + i), b = VPM_LOAD(x + S8 + i);
            VPM_MM(a, b);
            VPM_STORE(x + i, a); VPM_STORE(x + S8 + i, b);
        }
        VPM_FN(vmerge_8)(x); VPM_FN(vmerge_8)(x + S8);
        return;
    }
#endif
    if (M == 32) {
        long long S8 = 8 * (long long)(VPM_LANES);
        for (long long i = 0; i < S8; i += VPM_LANES) {
            VPM_VEC a0 = VPM_LOAD(x + i),          a1 = VPM_LOAD(x + S8 + i);
            VPM_VEC a2 = VPM_LOAD(x + 2 * S8 + i), a3 = VPM_LOAD(x + 3 * S8 + i);
            VPM_MM2(a0, a2, a1, a3); VPM_MM2(a0, a1, a2, a3);
            VPM_STORE(x + i, a0);          VPM_STORE(x + S8 + i, a1);
            VPM_STORE(x + 2 * S8 + i, a2); VPM_STORE(x + 3 * S8 + i, a3);
        }
        for (int i = 0; i < 4; i++) VPM_FN(vmerge_8)(x + S8 * i);
        return;
    }
#endif
    long long P = M >> 3, p = P * VPM_LANES;
    for (long long i = 0; i < p; i += VPM_LANES) {
        VPM_VEC x0 = VPM_LOAD(x + i),         x1 = VPM_LOAD(x + p + i);
        VPM_VEC x2 = VPM_LOAD(x + 2 * p + i), x3 = VPM_LOAD(x + 3 * p + i);
        VPM_VEC x4 = VPM_LOAD(x + 4 * p + i), x5 = VPM_LOAD(x + 5 * p + i);
        VPM_VEC x6 = VPM_LOAD(x + 6 * p + i), x7 = VPM_LOAD(x + 7 * p + i);
        VPM_MM4(x0, x4, x1, x5, x2, x6, x3, x7);
        VPM_MM4(x0, x2, x1, x3, x4, x6, x5, x7);
        VPM_MM4(x0, x1, x2, x3, x4, x5, x6, x7);
        VPM_STORE(x + i, x0);         VPM_STORE(x + p + i, x1);
        VPM_STORE(x + 2 * p + i, x2); VPM_STORE(x + 3 * p + i, x3);
        VPM_STORE(x + 4 * p + i, x4); VPM_STORE(x + 5 * p + i, x5);
        VPM_STORE(x + 6 * p + i, x6); VPM_STORE(x + 7 * p + i, x7);
    }
    for (int i = 0; i < 8; i++) VPM_FN(vmerge_up)(x + p * i, P);
}
#endif /* !VPM_NO_VMERGE */
#endif /* !VPM_VS16_ONLY */
#endif /* !VPM_REVERSE_ONLY */

#ifndef VPM_NO_REVERSE
TTSORT_NOINLINE static void VPM_FN(reverse)(VPM_TY *x, long long n) {
    long long i = 0, j = n;
    while (j - i >= 2 * VPM_LANES) {
        VPM_VEC a = VPM_LOAD(x + i), b = VPM_LOAD(x + j - VPM_LANES);
        VPM_STORE(x + i, VPM_REV(b));
        VPM_STORE(x + j - VPM_LANES, VPM_REV(a));
        i += VPM_LANES; j -= VPM_LANES;
    }
    for (long long r = j - 1; i < r; i++, r--) {
        VPM_TY t = x[i]; x[i] = x[r]; x[r] = t;
    }
}
#endif
#ifdef VPM_EMIT_REVERSE_XOR
TTSORT_NOINLINE static void VPM_FN(reverse_xor)(VPM_TY *x, long long n) {
    VPM_VEC vpm_sign = VPM_SIGN_VEC;
    long long i = 0, j = n;
    while (j - i >= 2 * VPM_LANES) {
        VPM_VEC a = VPM_LOAD(x + i), b = VPM_LOAD(x + j - VPM_LANES);
        VPM_STORE(x + i, VPM_XOR(VPM_REV(b), vpm_sign));
        VPM_STORE(x + j - VPM_LANES, VPM_XOR(VPM_REV(a), vpm_sign));
        i += VPM_LANES; j -= VPM_LANES;
    }
    long long r = j - 1;
    TTSORT_NOVEC
    for (; i < r; i++, r--) {
        VPM_TY ta = (VPM_TY)((uint64_t)x[i] ^ (VPM_SIGN_SCALAR));
        VPM_TY tb = (VPM_TY)((uint64_t)x[r] ^ (VPM_SIGN_SCALAR));
        x[i] = tb; x[r] = ta;
    }
    if (i == r) x[i] = (VPM_TY)((uint64_t)x[i] ^ (VPM_SIGN_SCALAR));
}
#endif

#undef VPM_FN
#undef VPM_CAT
#undef VPM_CAT2
#undef VPM_PFX
#undef VPM_TY
#undef VPM_VEC
#undef VPM_LOAD
#undef VPM_STORE
#undef VPM_MM
#undef VPM_MM2
#undef VPM_MM4
#undef VPM_REV
#undef VPM_LANES
#undef VPM_CUSTOM_VS16
#undef VPM_REGS_32
#undef VPM_ENABLE_BLOCKED_F4
#undef VPM_BLK_MIN_STRIDE
#undef VPM_REVERSE_ONLY
#undef VPM_VS16_ONLY
#undef VPM_NO_REVERSE
#undef VPM_NO_VMERGE
#undef VPM_EMIT_VS6
#undef VPM_EMIT_3X
#undef VPM_NO_VM2_12
#undef VPM_EMIT_VMERGE_16
#undef VPM_EMIT_XOR_IN
#undef VPM_EMIT_REVERSE_XOR
#undef VPM_XOR
#undef VPM_SIGN_VEC
#undef VPM_SIGN_SCALAR
#undef VPM_BARRIER
#undef VPM_A64_BARRIER
#undef VPM_HIDE_PTR
