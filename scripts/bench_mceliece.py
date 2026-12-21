#!/usr/bin/env python3
"""ISA-cooldown interleaved benchmark of Classic McEliece AVX-512 vs SUPERCOP avx.

Uses explicit vzeroupper + 5ms sleep + scalar warmup cooldown between AVX-512 and AVX2
measurement blocks so Intel AVX-512 turbo downclocking (License 2 -> License 0 decay)
cannot bias AVX2 numbers. Runs balanced ABBA blocks (ref -> 512 -> 512 -> ref) and
reports median CPU cycles (rdtscp) across keypair, pk_gen, controlbits, apply_benes2x,
enc, and dec.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

from verify_kat_checksum import build_avx512_objects, build_ref_objects, build_support_objects, run

PARAMS = ["mceliece348864", "mceliece348864f", "mceliece6688128", "mceliece6688128f"]

BENCH_C = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <x86intrin.h>

static uint64_t rng_s[4];
static void rng_seed(uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        rng_s[i] = z ^ (z >> 31);
    }
}
static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t rng_next(void) {
    uint64_t res = rotl64(rng_s[1] * 5, 7) * 9;
    uint64_t t = rng_s[1] << 17;
    rng_s[2] ^= rng_s[0]; rng_s[3] ^= rng_s[1]; rng_s[1] ^= rng_s[2]; rng_s[0] ^= rng_s[3];
    rng_s[2] ^= t; rng_s[3] = rotl64(rng_s[3], 45);
    return res;
}
void randombytes(unsigned char *x, unsigned long long xlen) {
    while (xlen >= 8) { uint64_t v = rng_next(); memcpy(x, &v, 8); x += 8; xlen -= 8; }
    if (xlen > 0) { uint64_t v = rng_next(); memcpy(x, &v, (size_t)xlen); }
}
void crypto_declassify(const void *x, unsigned long long xlen) { (void)x; (void)xlen; }

/* Explicit ISA/frequency cooldown: vzeroupper + 5ms nanosleep (exceeds Skylake-X/Cascade Lake
 * ~0.6-2ms AVX-512 turbo license decay timer) + scalar ALU warmup to settle CPU P-state. */
static volatile uint64_t cooldown_sink = 0;
static void isa_cooldown(void) {
    _mm256_zeroupper();
    struct timespec ts = { 0, 5000000L }; /* 5 ms */
    nanosleep(&ts, NULL);
    uint64_t x = 0x123456789ABCDEF0ULL ^ cooldown_sink;
    for (int i = 0; i < 200000; i++) {
        x = (x * 6364136223846793005ULL) + 1442695040888963407ULL;
    }
    cooldown_sink = x;
}

static inline uint64_t rdtsc_begin(void) {
    unsigned int aux;
    _mm_lfence();
    return __rdtscp(&aux);
}
static inline uint64_t rdtsc_end(void) {
    unsigned int aux;
    uint64_t t = __rdtscp(&aux);
    _mm_lfence();
    return t;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}
static uint64_t median_u64(uint64_t *a, int n) {
    qsort(a, (size_t)n, sizeof(uint64_t), cmp_u64);
    return a[n / 2];
}

/* API symbols */
extern int avx512_keypair(unsigned char *, unsigned char *);
extern int avx512_enc(unsigned char *, unsigned char *, const unsigned char *);
extern int avx512_dec(unsigned char *, const unsigned char *, const unsigned char *);
extern void avx512b_controlbitsfrompermutation(unsigned char *, const int16_t *, long long, long long);
extern void avx512b_apply_benes(unsigned char *, const unsigned char *, int);
#ifdef F_VARIANT
extern int avx512b_pk_gen(unsigned char *, const unsigned char *, uint32_t *, int16_t *, uint64_t *);
extern int ref_pk_gen(unsigned char *, const unsigned char *, uint32_t *, int16_t *, uint64_t *);
#else
extern int avx512b_pk_gen(unsigned char *, const unsigned char *, uint32_t *, int16_t *);
extern int ref_pk_gen(unsigned char *, const unsigned char *, uint32_t *, int16_t *);
#endif
extern int ref_keypair(unsigned char *, unsigned char *);
extern int ref_enc(unsigned char *, unsigned char *, const unsigned char *);
extern int ref_dec(unsigned char *, const unsigned char *, const unsigned char *);
extern void ref_controlbitsfrompermutation(unsigned char *, const int16_t *, long long, long long);
extern void ref_load_bits(void *, const unsigned char *);
extern void ref_benes(void *, void *, int);

static void print_row(const char *op, uint64_t ref_cyc, uint64_t avx512_cyc) {
    double sp = (double)ref_cyc / (double)avx512_cyc;
    printf("  %-14s | ref_avx: %11llu cyc | avx512: %11llu cyc | speedup: %6.2fx\n",
           op, (unsigned long long)ref_cyc, (unsigned long long)avx512_cyc, sp);
}

/* Balanced ABBA block runner with explicit ISA cooldown before EVERY block:
 *   block 0: ref (first half)  -> cooldown ->
 *   block 1: 512 (first half)  -> cooldown ->
 *   block 2: 512 (second half) -> cooldown ->
 *   block 3: ref (second half)
 * Identical seeds/inputs are used for ref and 512 across both halves. */
#define RUN_ABBA(NAME, N_TOTAL, WARMUP, BODY_REF, BODY_512) do { \
    const int _n = (N_TOTAL); \
    const int _h = _n / 2; \
    uint64_t _r[256], _a[256]; \
    isa_cooldown(); \
    for (int _w = 0; _w < (WARMUP); _w++) { int i = _w; BODY_REF; } \
    for (int i = 0; i < _h; i++) { uint64_t _t0 = rdtsc_begin(); BODY_REF; uint64_t _t1 = rdtsc_end(); _r[i] = _t1 - _t0; } \
    isa_cooldown(); \
    for (int _w = 0; _w < (WARMUP); _w++) { int i = _w; BODY_512; } \
    for (int i = 0; i < _h; i++) { uint64_t _t0 = rdtsc_begin(); BODY_512; uint64_t _t1 = rdtsc_end(); _a[i] = _t1 - _t0; } \
    isa_cooldown(); \
    for (int _w = 0; _w < (WARMUP); _w++) { int i = _h + _w; BODY_512; } \
    for (int i = _h; i < _n; i++) { uint64_t _t0 = rdtsc_begin(); BODY_512; uint64_t _t1 = rdtsc_end(); _a[i] = _t1 - _t0; } \
    isa_cooldown(); \
    for (int _w = 0; _w < (WARMUP); _w++) { int i = _h + _w; BODY_REF; } \
    for (int i = _h; i < _n; i++) { uint64_t _t0 = rdtsc_begin(); BODY_REF; uint64_t _t1 = rdtsc_end(); _r[i] = _t1 - _t0; } \
    print_row((NAME), median_u64(_r, _n), median_u64(_a, _n)); \
} while (0)

int main(void) {
    unsigned char *pk1 = aligned_alloc(64, ((PK_BYTES + 63) / 64) * 64);
    unsigned char *pk2 = aligned_alloc(64, ((PK_BYTES + 63) / 64) * 64);
    unsigned char *pk_tmp = aligned_alloc(64, ((PK_BYTES + 63) / 64) * 64);
    unsigned char *sk1 = aligned_alloc(64, ((SK_BYTES + 63) / 64) * 64);
    unsigned char *sk2 = aligned_alloc(64, ((SK_BYTES + 63) / 64) * 64);
    unsigned char *c1  = aligned_alloc(64, ((CT_BYTES + 63) / 64) * 64);
    unsigned char *k1  = aligned_alloc(64, 64);
    unsigned char *t1  = aligned_alloc(64, 64);
    unsigned char *t2  = aligned_alloc(64, 64);

    /* 1. keypair */
    const int N_KP = (GFBITS == 12) ? 20 : 12;
    RUN_ABBA("keypair", N_KP, 2,
        { rng_seed(0x100000ULL + (uint64_t)i); ref_keypair(pk2, sk2); },
        { rng_seed(0x100000ULL + (uint64_t)i); avx512_keypair(pk1, sk1); });

    /* 2. pk_gen (non-singular input, using scratch pk_tmp so pk1 stays matched to sk1) */
    uint32_t perm[1 << GFBITS];
    int16_t pi[1 << GFBITS];
    uint64_t piv = 0;
    const unsigned char *irr = sk1 + 40;
    for (uint64_t s = 1; ; s++) {
        rng_seed(s * 0x12345ULL);
        randombytes((unsigned char *)perm, sizeof(perm));
#ifdef F_VARIANT
        if (avx512b_pk_gen(pk_tmp, irr, perm, pi, &piv) == 0) break;
#else
        if (avx512b_pk_gen(pk_tmp, irr, perm, pi) == 0) break;
#endif
    }
    const int N_PK = (GFBITS == 12) ? 20 : 12;
#ifdef F_VARIANT
    RUN_ABBA("pk_gen", N_PK, 2,
        { (void)i; ref_pk_gen(pk2, irr, perm, pi, &piv); },
        { (void)i; avx512b_pk_gen(pk_tmp, irr, perm, pi, &piv); });
#else
    RUN_ABBA("pk_gen", N_PK, 2,
        { (void)i; ref_pk_gen(pk2, irr, perm, pi); },
        { (void)i; avx512b_pk_gen(pk_tmp, irr, perm, pi); });
#endif

    /* 3. controlbits */
    unsigned char cb1[COND_BYTES], cb2[COND_BYTES];
    RUN_ABBA("controlbits", 40, 4,
        { (void)i; ref_controlbitsfrompermutation(cb2, pi, GFBITS, 1 << GFBITS); },
        { (void)i; avx512b_controlbitsfrompermutation(cb1, pi, GFBITS, 1 << GFBITS); });

    /* 4. apply_benes2x */
    unsigned char rbuf[(1 << GFBITS) / 8] __attribute__((aligned(64)));
    unsigned char bits_int[25 * 32 * 16] __attribute__((aligned(64)));
    memset(rbuf, 0x5A, sizeof(rbuf));
    RUN_ABBA("apply_benes2x", 200, 10,
        { (void)i; ref_load_bits(bits_int, cb1); ref_benes(rbuf, bits_int, 1); ref_benes(rbuf, bits_int, 0); },
        { (void)i; avx512b_apply_benes(rbuf, cb1, 1); avx512b_apply_benes(rbuf, cb1, 0); });

    /* Regenerate a clean matched (pk1, sk1) pair and verify round-trip shared secret before enc/dec timing */
    rng_seed(0xABCDEF0123456789ULL);
    avx512_keypair(pk1, sk1);
    rng_seed(0x9876543210FEDCBAULL);
    avx512_enc(c1, k1, pk1);
    ref_dec(t2, c1, sk1);
    avx512_dec(t1, c1, sk1);
    if (memcmp(t1, k1, 32) != 0 || memcmp(t2, k1, 32) != 0) {
        fprintf(stderr, "FATAL: matched keypair enc/dec shared-secret mismatch before timing\\n");
        return 2;
    }

    /* 5. enc */
    RUN_ABBA("enc", 100, 8,
        { rng_seed(0x555555ULL + (uint64_t)i); ref_enc(c1, k1, pk1); },
        { rng_seed(0x555555ULL + (uint64_t)i); avx512_enc(c1, k1, pk1); });

    /* Re-encapsulate cleanly with matched pk1 and verify shared secret before dec timing */
    rng_seed(0x9876543210FEDCBAULL);
    avx512_enc(c1, k1, pk1);
    ref_dec(t2, c1, sk1);
    avx512_dec(t1, c1, sk1);
    if (memcmp(t1, k1, 32) != 0 || memcmp(t2, k1, 32) != 0) {
        fprintf(stderr, "FATAL: dec pre-timing shared-secret mismatch\\n");
        return 2;
    }

    /* 6. dec */
    RUN_ABBA("dec", 100, 8,
        { (void)i; ref_dec(t2, c1, sk1); },
        { (void)i; avx512_dec(t1, c1, sk1); });

    free(pk1); free(pk2); free(pk_tmp); free(sk1); free(sk2); free(c1); free(k1); free(t1); free(t2);
    return 0;
}
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kem-root", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parent.parent / "crypto_kem")
    ap.add_argument("--ref-root", type=pathlib.Path, default=pathlib.Path("/tmp/supercop-20261216"))
    ap.add_argument("--cc", default=os.environ.get("CC", "gcc"))
    ap.add_argument("--params", default=",".join(PARAMS))
    ap.add_argument("--ttsort-lib", type=pathlib.Path, default=None,
                    help="Optional path to libttsort.a to back crypto_sort_{int32,int64} instead of SUPERCOP 2026avx2")
    args = ap.parse_args()

    sort_label = f"ttsort ({args.ttsort_lib.name})" if args.ttsort_lib else "SUPERCOP 2026avx2"
    params = [p.strip() for p in args.params.split(",") if p.strip()]
    with tempfile.TemporaryDirectory(prefix="mc512-bench-") as td_s:
        td = pathlib.Path(td_s)
        supp_objs = build_support_objects(args.cc, args.ref_root, td, ttsort_lib=args.ttsort_lib)
        bench_c = td / "bench.c"
        bench_c.write_text(BENCH_C)

        for param in params:
            print(f"=== {param} (ABBA + 5ms ISA cooldown | crypto_sort: {sort_label} | CC={args.cc}) ===", flush=True)
            ref_objs = build_ref_objects(args.cc, args.ref_root, param, td, "-O3", "ref")
            avx512_objs = build_avx512_objects(
                args.cc, args.kem_root, param, td, "-O3",
                "avx512_keypair", "avx512_enc", "avx512_dec", "avx512b"
            )
            api = (args.kem_root / param / "avx512" / "api.h").read_text()
            defs = {}
            for line in api.splitlines():
                parts = line.split()
                if len(parts) == 3 and parts[0] == "#define":
                    defs[parts[1]] = parts[2]
            gfbits = 12 if "348864" in param else 13
            cond_bytes = (1 << (gfbits - 4)) * (2 * gfbits - 1)
            extra = ["-DF_VARIANT=1"] if param.endswith("f") else []

            exe = td / f"bench_{param}"
            r = run([
                args.cc, "-O3", "-mavx2", *extra,
                f"-DGFBITS={gfbits}",
                f"-DCOND_BYTES={cond_bytes}",
                f"-DPK_BYTES={defs['CRYPTO_PUBLICKEYBYTES']}",
                f"-DSK_BYTES={defs['CRYPTO_SECRETKEYBYTES']}",
                f"-DCT_BYTES={defs['CRYPTO_CIPHERTEXTBYTES']}",
                f"-DSS_BYTES={defs['CRYPTO_BYTES']}",
                str(bench_c), *(str(o) for o in avx512_objs), *(str(o) for o in ref_objs), *(str(o) for o in supp_objs),
                "-o", str(exe),
            ])
            if r.returncode != 0:
                print(f"FAIL [bench-link] {param}:\n{r.stderr}", file=sys.stderr)
                return 1
            r = run([str(exe)])
            if r.returncode != 0:
                print(f"FAIL [bench-run] {param}:\n{r.stdout}{r.stderr}", file=sys.stderr)
                return 1
            sys.stdout.write(r.stdout)
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
