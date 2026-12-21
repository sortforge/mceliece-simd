/*
 * Shared recursive tail driver and public type-flip wrappers (int/uint/float, up/down).
 *
 * Required macros before #include:
 *   PUB_PFX            - internal helper prefix (e.g. tt32, tt64, tt512_32, v128_32)
 *   PUB_B              - backend name (avx2, avx512, neon, sse42, wasm128, sve, rvv)
 *   PUB_BITS           - 32 or 64
 *   PUB_VEC            - SIMD vector type
 *   PUB_LANES          - vector lane count (compile-time constant or runtime VLA count)
 *   PUB_LOAD(p)        - unaligned vector load
 *   PUB_STORE(p, v)    - unaligned vector store
 *   PUB_SET1(c)        - broadcast signed scalar constant
 *   PUB_XOR(a, b)      - bitwise vector XOR
 *   PUB_FLOAT_FLIP(v)  - IEEE-754 totalOrder involutive vector flip
 *   PUB_DOWN_POW2_MIN  - minimum power-of-2 n using direct sort_pow2(x, n, 1)
 *   PUB_Q_INIT         - initial power-of-2 q in recursive tail
 *   PUB_3Q2_MIN_Q      - minimum q for 3q/2 fast path
 *   PUB_3Q4_MIN_N      - minimum n for 3q/4 split fast path
 *   PUB_SORT_POW2      - sort_pow2(x, n, down) function
 *   PUB_V_POW2         - V_pow2(x, n, down) function
 *   PUB_3STAGE_6_UP    - 3stage_6_up(x, r, r) function
 *   PUB_3STAGE_6_DOWN  - 3stage_6_down(x, r) function
 *   PUB_V_SORT         - V_sort(x, q, n) function
 *   PUB_REVERSE        - reverse(x, n) function
 *
 * Optional:
 *   PUB_3Q2_MIN_Q                - minimum q for 3q/2 fast path
 *   PUB_3Q4_MIN_Q                - minimum q for 3q/4 fast path
 *   PUB_INT_DN_HOOK(x, n)        - early return hook for int_down
 *   PUB_UINT_HOOK(x, n, down)    - early return hook for uint / uint_down
 *   PUB_FLT_HOOK(x, n, down)     - early return hook for float / float_down
 */

#define PUB_CAT2(a, b) a##_##b
#define PUB_CAT(a, b)  PUB_CAT2(a, b)
#define PUB_FN(name)   PUB_CAT(PUB_PFX, name)
#define PUB_SYM(name)  PUB_CAT(ttsort, PUB_CAT(PUB_B, name))

#if PUB_BITS == 32
#ifdef PUB_NATIVE_UINT
#define PUB_TY          uint32_t
#define PUB_INT_SYM     PUB_SYM(uint32)
#define PUB_INT_DN_SYM  PUB_SYM(uint32_down)
#else
#define PUB_TY          int32_t
#define PUB_UTY         uint32_t
#define PUB_FTY         float
#define PUB_SIGN_BIT    0x80000000u
#define PUB_FLIP_SCALAR ttsort_flip_f32_scalar
#define PUB_INT_SYM     PUB_SYM(int32)
#define PUB_INT_DN_SYM  PUB_SYM(int32_down)
#define PUB_UINT_SYM    PUB_SYM(uint32)
#define PUB_UINT_DN_SYM PUB_SYM(uint32_down)
#define PUB_FLT_SYM     PUB_SYM(float32)
#define PUB_FLT_DN_SYM  PUB_SYM(float32_down)
#endif
#elif PUB_BITS == 64
#ifdef PUB_NATIVE_UINT
#define PUB_TY          uint64_t
#define PUB_INT_SYM     PUB_SYM(uint64)
#define PUB_INT_DN_SYM  PUB_SYM(uint64_down)
#else
#define PUB_TY          int64_t
#define PUB_UTY         uint64_t
#define PUB_FTY         double
#define PUB_SIGN_BIT    0x8000000000000000ULL
#define PUB_FLIP_SCALAR ttsort_flip_f64_scalar
#define PUB_INT_SYM     PUB_SYM(int64)
#define PUB_INT_DN_SYM  PUB_SYM(int64_down)
#define PUB_UINT_SYM    PUB_SYM(uint64)
#define PUB_UINT_DN_SYM PUB_SYM(uint64_down)
#define PUB_FLT_SYM     PUB_SYM(float64)
#define PUB_FLT_DN_SYM  PUB_SYM(float64_down)
#endif
#else
#error "PUB_BITS must be 32 or 64"
#endif

TTSORT_INTERNAL void PUB_INT_SYM(PUB_TY *x, long long n);

static void PUB_FN(sort_3q2)(PUB_TY *x, long long q) {
#ifdef PUB_SORT_3POW2
    if (PUB_SORT_3POW2(x, q + (q >> 1), 0)) return;
#endif
    long long r = q >> 2;
    PUB_SORT_POW2(x, 4 * r, 1);
    PUB_SORT_POW2(x + 4 * r, 2 * r, 0);
    PUB_3STAGE_6_UP(x, r, r);
    for (int i = 0; i < 6; i++) PUB_V_POW2(x + i * r, r, 0);
}

static inline void PUB_FN(sort_tail)(PUB_TY *x, long long n) {
    long long q = (PUB_Q_INIT);
    while (q < n - q) q <<= 1;
#ifdef PUB_3Q2_MIN_Q
    if (n == q + (q >> 1) && q >= (PUB_3Q2_MIN_Q)) {
#else
    if (n == q + (q >> 1)) {
#endif
        PUB_FN(sort_3q2)(x, q);
        return;
    }
#ifdef PUB_3Q4_MIN_Q
    if (n >= (PUB_3Q4_MIN_N) && q >= (PUB_3Q4_MIN_Q) && n <= q + (q >> 1) + (q >> 2)) {
#else
    if (n >= (PUB_3Q4_MIN_N) && n <= q + (q >> 1) + (q >> 2)) {
#endif
        long long m = (q >> 1) + (q >> 2);
#ifdef PUB_SORT_3POW2
        if (!PUB_SORT_3POW2(x, m, 1))
#endif
        {
            long long r = q >> 3;
            PUB_SORT_POW2(x, 4 * r, 0);
            PUB_SORT_POW2(x + 4 * r, 2 * r, 1);
            PUB_3STAGE_6_DOWN(x, r);
            for (int i = 0; i < 6; i++) PUB_V_POW2(x + i * r, r, 1);
        }
        PUB_INT_SYM(x + m, n - m);
    } else {
        PUB_SORT_POW2(x, q, 1);
        PUB_INT_SYM(x + q, n - q);
    }
    PUB_V_SORT(x, q, n);
}

void PUB_INT_DN_SYM(PUB_TY *x, long long n) {
    if (n <= 1) return;
#ifdef PUB_INT_DN_HOOK
    PUB_INT_DN_HOOK(x, n);
#endif
    if (!(n & (n - 1)) && n >= (long long)(PUB_DOWN_POW2_MIN)) {
        PUB_SORT_POW2(x, n, 1);
        return;
    }
#ifdef PUB_SORT_3POW2
    if (ttsort_is_3pow2(n) && PUB_SORT_3POW2(x, n, 1)) return;
#endif
    PUB_INT_SYM(x, n);
    PUB_REVERSE(x, n);
}

#if !defined(PUB_NATIVE_UINT) && !defined(PUB_SKIP_UINT)
void PUB_UINT_SYM(PUB_UTY *x, long long n) {
    if (n <= 1) return;
#ifdef PUB_UINT_HOOK
    PUB_UINT_HOOK(x, n, 0);
#endif
    long long W = (long long)(PUB_LANES);
    PUB_VEC sign = PUB_SET1((PUB_TY)PUB_SIGN_BIT);
    long long i = 0;
    for (; i + W <= n; i += W) PUB_STORE(x + i, PUB_XOR(PUB_LOAD(x + i), sign));
    TTSORT_NOVEC
    for (; i < n; i++) x[i] ^= PUB_SIGN_BIT;
    PUB_INT_SYM((PUB_TY *)x, n);
    for (i = 0; i + W <= n; i += W) PUB_STORE(x + i, PUB_XOR(PUB_LOAD(x + i), sign));
    TTSORT_NOVEC
    for (; i < n; i++) x[i] ^= PUB_SIGN_BIT;
}

void PUB_UINT_DN_SYM(PUB_UTY *x, long long n) {
    if (n <= 1) return;
#ifdef PUB_UINT_HOOK
    PUB_UINT_HOOK(x, n, 1);
#endif
    PUB_UINT_SYM(x, n);
    PUB_REVERSE((PUB_TY *)x, n);
}
#endif

#if !defined(PUB_NATIVE_UINT) && !defined(PUB_SKIP_FLOAT)
static inline void PUB_FN(float_flip_arr)(PUB_FTY *x, long long n) {
    long long W = (long long)(PUB_LANES);
    long long i = 0;
    for (; i + W <= n; i += W) PUB_STORE(x + i, PUB_FLOAT_FLIP(PUB_LOAD(x + i)));
    PUB_FLIP_SCALAR(x, i, n);
}

void PUB_FLT_SYM(PUB_FTY *x, long long n) {
    if (n <= 1) return;
#ifdef PUB_FLT_HOOK
    PUB_FLT_HOOK(x, n, 0);
#endif
    PUB_FN(float_flip_arr)(x, n);
    PUB_INT_SYM((PUB_TY *)x, n);
    PUB_FN(float_flip_arr)(x, n);
}

void PUB_FLT_DN_SYM(PUB_FTY *x, long long n) {
    if (n <= 1) return;
#ifdef PUB_FLT_HOOK
    PUB_FLT_HOOK(x, n, 1);
#endif
    PUB_FLT_SYM(x, n);
    PUB_REVERSE((PUB_TY *)x, n);
}
#endif

#undef PUB_CAT2
#undef PUB_CAT
#undef PUB_FN
#undef PUB_SYM
#undef PUB_TY
#ifdef PUB_UTY
#undef PUB_UTY
#endif
#ifdef PUB_FTY
#undef PUB_FTY
#endif
#ifdef PUB_SIGN_BIT
#undef PUB_SIGN_BIT
#endif
#ifdef PUB_FLIP_SCALAR
#undef PUB_FLIP_SCALAR
#endif
#undef PUB_INT_SYM
#undef PUB_INT_DN_SYM
#ifdef PUB_UINT_SYM
#undef PUB_UINT_SYM
#endif
#ifdef PUB_UINT_DN_SYM
#undef PUB_UINT_DN_SYM
#endif
#ifdef PUB_FLT_SYM
#undef PUB_FLT_SYM
#endif
#ifdef PUB_FLT_DN_SYM
#undef PUB_FLT_DN_SYM
#endif
#undef PUB_PFX
#undef PUB_B
#undef PUB_BITS
#ifdef PUB_VEC
#undef PUB_VEC
#endif
#ifdef PUB_LANES
#undef PUB_LANES
#endif
#ifdef PUB_LOAD
#undef PUB_LOAD
#endif
#ifdef PUB_STORE
#undef PUB_STORE
#endif
#ifdef PUB_SET1
#undef PUB_SET1
#endif
#ifdef PUB_XOR
#undef PUB_XOR
#endif
#ifdef PUB_FLOAT_FLIP
#undef PUB_FLOAT_FLIP
#endif
#undef PUB_DOWN_POW2_MIN
#undef PUB_Q_INIT
#ifdef PUB_3Q2_MIN_Q
#undef PUB_3Q2_MIN_Q
#endif
#undef PUB_3Q4_MIN_N
#ifdef PUB_3Q4_MIN_Q
#undef PUB_3Q4_MIN_Q
#endif
#undef PUB_SORT_POW2
#undef PUB_V_POW2
#undef PUB_3STAGE_6_UP
#undef PUB_3STAGE_6_DOWN
#undef PUB_V_SORT
#undef PUB_REVERSE
#ifdef PUB_INT_DN_HOOK
#undef PUB_INT_DN_HOOK
#endif
#ifdef PUB_UINT_HOOK
#undef PUB_UINT_HOOK
#endif
#ifdef PUB_FLT_HOOK
#undef PUB_FLT_HOOK
#endif
#ifdef PUB_NATIVE_UINT
#undef PUB_NATIVE_UINT
#endif
#ifdef PUB_SKIP_UINT
#undef PUB_SKIP_UINT
#endif
#ifdef PUB_SKIP_FLOAT
#undef PUB_SKIP_FLOAT
#endif
#ifdef PUB_SORT_3POW2
#undef PUB_SORT_3POW2
#endif
