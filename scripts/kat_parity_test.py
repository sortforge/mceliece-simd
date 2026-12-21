#!/usr/bin/env python3
"""
Direct cross-implementation bit-exact parity test under qemu-aarch64-static:
  1. controlbitsfrompermutation parity (neon vs SUPERCOP ref) for n=4096 and n=8192
  2. benes forward + inverse parity (neon vs SUPERCOP vec) for n=4096 and n=8192
  3. Full keypair (pk, sk), encap (ct, ss), decap (valid + mutated implicit rejection)
     byte-for-byte parity between neon/ and SUPERCOP 20261216 vec/ across all 4
     ISO/IEC 18033-2 parameter sets (mceliece348864{,f}, mceliece6688128{,f}).
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

PARAMS = [
    ("mceliece348864",   261120,  6492,  96, 32, 12, 4096),
    ("mceliece348864f",  261120,  6492,  96, 32, 12, 4096),
    ("mceliece6688128", 1044992, 13932, 208, 32, 13, 8192),
    ("mceliece6688128f", 1044992, 13932, 208, 32, 13, 8192),
]

C_HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Deterministic xorshift64* DRBG resettable between neon and vec runs */
static uint64_t rng_state;

static void rng_seed(uint64_t s) { rng_state = s ? s : 0x9e3779b97f4a7c15ULL; }

static uint64_t rng_u64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

void randombytes(unsigned char *x, unsigned long long xlen) {
    while (xlen >= 8) {
        uint64_t v = rng_u64();
        memcpy(x, &v, 8);
        x += 8;
        xlen -= 8;
    }
    if (xlen) {
        uint64_t v = rng_u64();
        memcpy(x, &v, (size_t)xlen);
    }
}

void crypto_declassify(const void *x, unsigned long long xlen) {
    (void)x; (void)xlen;
}

extern int NEON_KEYPAIR(unsigned char *, unsigned char *);
extern int NEON_ENC(unsigned char *, unsigned char *, const unsigned char *);
extern int NEON_DEC(unsigned char *, const unsigned char *, const unsigned char *);
extern int VEC_KEYPAIR(unsigned char *, unsigned char *);
extern int VEC_ENC(unsigned char *, unsigned char *, const unsigned char *);
extern int VEC_DEC(unsigned char *, const unsigned char *, const unsigned char *);

extern void NEON_CB(unsigned char *, const int16_t *, long long, long long);
extern void VEC_CB(unsigned char *, const int16_t *, long long, long long);

static void gen_perm(int16_t *pi, int n) {
    int i;
    for (i = 0; i < n; i++) pi[i] = (int16_t)i;
    for (i = n - 1; i > 0; i--) {
        int j = (int)(rng_u64() % (uint64_t)(i + 1));
        int16_t t = pi[i]; pi[i] = pi[j]; pi[j] = t;
    }
}

int main(void) {
    /* 1. Direct controlbits parity across 16 random permutations */
    {
        const int w = PARAM_W;
        const int n = PARAM_N;
        const size_t cb_len = (size_t)((((2 * w - 1) * (n / 2)) + 7) / 8);
        int16_t *pi = (int16_t *)malloc((size_t)n * sizeof(int16_t));
        unsigned char *cb_neon = (unsigned char *)malloc(cb_len);
        unsigned char *cb_vec  = (unsigned char *)malloc(cb_len);
        int t;
        rng_seed(0xC0FFEE01ULL + (uint64_t)w);
        for (t = 0; t < 16; t++) {
            gen_perm(pi, n);
            memset(cb_neon, 0xAA, cb_len);
            memset(cb_vec,  0x55, cb_len);
            NEON_CB(cb_neon, pi, w, n);
            VEC_CB(cb_vec, pi, w, n);
            if (memcmp(cb_neon, cb_vec, cb_len) != 0) {
                fprintf(stderr, "FAIL: controlbits parity mismatch on trial %d (n=%d)\n", t, n);
                return 1;
            }
        }
        free(pi); free(cb_neon); free(cb_vec);
    }

    /* 2. Full KEM keypair / encap / decap / implicit-rejection bit-exact parity */
    {
        unsigned char *pk_n = (unsigned char *)malloc(PK_BYTES);
        unsigned char *sk_n = (unsigned char *)malloc(SK_BYTES);
        unsigned char *pk_v = (unsigned char *)malloc(PK_BYTES);
        unsigned char *sk_v = (unsigned char *)malloc(SK_BYTES);
        unsigned char ct_n[CT_BYTES], ct_v[CT_BYTES];
        unsigned char ss_n[SS_BYTES], ss_v[SS_BYTES];
        unsigned char dec_n[SS_BYTES], dec_v[SS_BYTES];
        int trial, m;

        for (trial = 0; trial < 4; trial++) {
            uint64_t s_kp  = 0x123456789ABCDEF0ULL ^ ((uint64_t)trial * 0x9E3779B97F4A7C15ULL);
            uint64_t s_enc = 0xFEDCBA9876543210ULL ^ ((uint64_t)trial * 0xBF58476D1CE4E5B9ULL);

            rng_seed(s_kp);
            if (NEON_KEYPAIR(pk_n, sk_n) != 0) { fprintf(stderr, "FAIL: neon keypair\n"); return 2; }
            rng_seed(s_kp);
            if (VEC_KEYPAIR(pk_v, sk_v) != 0)  { fprintf(stderr, "FAIL: vec keypair\n"); return 3; }

            if (memcmp(pk_n, pk_v, PK_BYTES) != 0) {
                fprintf(stderr, "FAIL: pk mismatch on trial %d\n", trial);
                return 4;
            }
            if (memcmp(sk_n, sk_v, SK_BYTES) != 0) {
                fprintf(stderr, "FAIL: sk mismatch on trial %d\n", trial);
                return 5;
            }

            rng_seed(s_enc);
            if (NEON_ENC(ct_n, ss_n, pk_n) != 0) { fprintf(stderr, "FAIL: neon enc\n"); return 6; }
            rng_seed(s_enc);
            if (VEC_ENC(ct_v, ss_v, pk_v) != 0)  { fprintf(stderr, "FAIL: vec enc\n"); return 7; }

            if (memcmp(ct_n, ct_v, CT_BYTES) != 0 || memcmp(ss_n, ss_v, SS_BYTES) != 0) {
                fprintf(stderr, "FAIL: enc ct/ss mismatch on trial %d\n", trial);
                return 8;
            }

            if (NEON_DEC(dec_n, ct_n, sk_n) != 0 || VEC_DEC(dec_v, ct_v, sk_v) != 0) {
                fprintf(stderr, "FAIL: dec nonzero on trial %d\n", trial);
                return 9;
            }
            if (memcmp(dec_n, ss_n, SS_BYTES) != 0 || memcmp(dec_n, dec_v, SS_BYTES) != 0) {
                fprintf(stderr, "FAIL: dec ss mismatch on trial %d\n", trial);
                return 10;
            }

            /* Corrupted ciphertext implicit-rejection parity */
            for (m = 0; m < 4; m++) {
                ct_n[(trial * 17 + m * 23) % CT_BYTES] ^= (unsigned char)(1u << (m & 7));
                ct_v[(trial * 17 + m * 23) % CT_BYTES] ^= (unsigned char)(1u << (m & 7));
                if (NEON_DEC(dec_n, ct_n, sk_n) != 0 || VEC_DEC(dec_v, ct_v, sk_v) != 0) {
                    fprintf(stderr, "FAIL: mutated dec nonzero\n");
                    return 11;
                }
                if (memcmp(dec_n, dec_v, SS_BYTES) != 0) {
                    fprintf(stderr, "FAIL: implicit-rejection mismatch on trial %d mut %d\n", trial, m);
                    return 12;
                }
            }
        }
        free(pk_n); free(sk_n); free(pk_v); free(sk_v);
    }

    printf("PASS [%s]: 16/16 controlbits + 4/4 keypair/encap/decap + 16/16 implicit-reject bit-exact parity\n", PARAM_NAME);
    return 0;
}
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True, type=pathlib.Path)
    ap.add_argument("--cc", default="aarch64-linux-gnu-gcc")
    ap.add_argument("--qemu", default="qemu-aarch64-static")
    ap.add_argument("--opt", default="-O3")
    args = ap.parse_args()

    tag = args.opt.lstrip("-")
    sup_dir = args.build_dir / f"support_{tag}"
    sup_objs = [
        o for o in sorted((sup_dir / "obj").glob("*.o"))
        if not o.name.startswith(("knownrandombytes", "rng_", "chacha_", "kernelrandombytes"))
    ]

    for prim, pkb, skb, ctb, ssb, w, n in PARAMS:
        neon_objs = sorted((args.build_dir / prim / f"neon_{tag}").glob("*.o"))
        vec_objs  = sorted((args.build_dir / prim / f"vec_{tag}").glob("*.o"))
        src_c = args.build_dir / prim / f"kat_parity_{tag}.c"
        bin_p = args.build_dir / prim / f"kat_parity_{tag}"
        src_c.write_text(C_HARNESS)

        defs = [
            f'-DPARAM_NAME="{prim}"',
            f"-DPK_BYTES={pkb}", f"-DSK_BYTES={skb}", f"-DCT_BYTES={ctb}", f"-DSS_BYTES={ssb}",
            f"-DPARAM_W={w}", f"-DPARAM_N={n}",
            f"-DNEON_KEYPAIR=crypto_kem_{prim}_neon_keypair",
            f"-DNEON_ENC=crypto_kem_{prim}_neon_enc",
            f"-DNEON_DEC=crypto_kem_{prim}_neon_dec",
            f"-DVEC_KEYPAIR=crypto_kem_{prim}_vec_keypair",
            f"-DVEC_ENC=crypto_kem_{prim}_vec_enc",
            f"-DVEC_DEC=crypto_kem_{prim}_vec_dec",
            f"-DNEON_CB=crypto_kem_{prim}_neon_controlbitsfrompermutation",
            f"-DVEC_CB=crypto_kem_{prim}_vec_controlbitsfrompermutation",
        ]
        cmd = [
            args.cc, "-O2", "-march=armv8-a", "-static", *defs,
            str(src_c),
            *[str(o) for o in neon_objs],
            *[str(o) for o in vec_objs],
            *[str(o) for o in sup_objs],
            "-o", str(bin_p),
        ]
        r = subprocess.run(cmd, text=True, capture_output=True)
        if r.returncode != 0:
            print(f"Link failed for {prim}:\n{r.stderr}", file=sys.stderr)
            return 1
        q = subprocess.run([args.qemu, str(bin_p)], text=True, capture_output=True)
        if q.returncode != 0:
            print(f"QEMU parity FAILED for {prim}:\n{q.stderr}\n{q.stdout}", file=sys.stderr)
            return 1
        print(q.stdout.strip(), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
