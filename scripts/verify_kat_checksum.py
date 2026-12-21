#!/usr/bin/env python3
"""Verify bit-exact KAT parity and official SUPERCOP checksumsmall (-O3, -Os) and checksumbig (-O3)
for all 4 Classic McEliece AVX-512 implementations against SUPERCOP reference.

Can run locally on an AVX-512 host or remotely on a Colab AVX-512 VM.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile

PARAMS = ["mceliece348864", "mceliece348864f", "mceliece6688128", "mceliece6688128f"]

KAT_DRIVER_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Simple deterministic xoshiro256** randombytes for bit-exact head-to-head KAT comparison */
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

extern int avx512_keypair(unsigned char *pk, unsigned char *sk);
extern int avx512_enc(unsigned char *c, unsigned char *k, const unsigned char *pk);
extern int avx512_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk);

extern int ref_keypair(unsigned char *pk, unsigned char *sk);
extern int ref_enc(unsigned char *c, unsigned char *k, const unsigned char *pk);
extern int ref_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk);

int main(void) {
    unsigned char *pk1 = malloc(PK_BYTES + 16), *pk2 = malloc(PK_BYTES + 16);
    unsigned char *sk1 = malloc(SK_BYTES + 16), *sk2 = malloc(SK_BYTES + 16);
    unsigned char *c1  = malloc(CT_BYTES + 16), *c2  = malloc(CT_BYTES + 16);
    unsigned char *k1  = malloc(SS_BYTES + 16), *k2  = malloc(SS_BYTES + 16);
    unsigned char *t1  = malloc(SS_BYTES + 16), *t2  = malloc(SS_BYTES + 16);

    /* Test unaligned pointers (+1) as well as aligned */
    for (int trial = 0; trial < 8; trial++) {
        int off = (trial & 1) ? 1 : 0;
        uint64_t s_kp = 0x123456789ABCDEF0ULL ^ (uint64_t)trial * 0x10001ULL;
        uint64_t s_en = 0xFEDCBA9876543210ULL ^ (uint64_t)trial * 0x20003ULL;

        rng_seed(s_kp);
        if (avx512_keypair(pk1 + off, sk1 + off) != 0) { fprintf(stderr, "avx512_keypair fail\n"); return 1; }
        rng_seed(s_kp);
        if (ref_keypair(pk2 + off, sk2 + off) != 0) { fprintf(stderr, "ref_keypair fail\n"); return 1; }

        if (memcmp(sk1 + off, sk2 + off, SK_BYTES) != 0) {
            for (size_t i = 0; i < SK_BYTES; i++) {
                if (sk1[off + i] != sk2[off + i]) {
                    fprintf(stderr, "SK MISMATCH trial=%d first diff byte=%zu (got %02x ref %02x)\n",
                            trial, i, sk1[off + i], sk2[off + i]);
                    break;
                }
            }
            return 1;
        }
        if (memcmp(pk1 + off, pk2 + off, PK_BYTES) != 0) {
            for (size_t i = 0; i < PK_BYTES; i++) {
                if (pk1[off + i] != pk2[off + i]) {
                    fprintf(stderr, "PK MISMATCH trial=%d first diff byte=%zu (got %02x ref %02x)\n",
                            trial, i, pk1[off + i], pk2[off + i]);
                    break;
                }
            }
            return 1;
        }

        rng_seed(s_en);
        if (avx512_enc(c1 + off, k1 + off, pk1 + off) != 0) { fprintf(stderr, "avx512_enc fail\n"); return 1; }
        rng_seed(s_en);
        if (ref_enc(c2 + off, k2 + off, pk2 + off) != 0) { fprintf(stderr, "ref_enc fail\n"); return 1; }

        if (memcmp(c1 + off, c2 + off, CT_BYTES) != 0 || memcmp(k1 + off, k2 + off, SS_BYTES) != 0) {
            fprintf(stderr, "ENC MISMATCH trial=%d\n", trial);
            return 1;
        }

        if (avx512_dec(t1 + off, c1 + off, sk1 + off) != 0) { fprintf(stderr, "avx512_dec fail\n"); return 1; }
        if (ref_dec(t2 + off, c2 + off, sk2 + off) != 0) { fprintf(stderr, "ref_dec fail\n"); return 1; }

        if (memcmp(t1 + off, k1 + off, SS_BYTES) != 0 || memcmp(t1 + off, t2 + off, SS_BYTES) != 0) {
            fprintf(stderr, "DEC MISMATCH trial=%d\n", trial);
            return 1;
        }

        /* Corrupted ciphertext implicit rejection parity */
        c1[off + (trial % CT_BYTES)] ^= 0x5A;
        c2[off + (trial % CT_BYTES)] ^= 0x5A;
        avx512_dec(t1 + off, c1 + off, sk1 + off);
        ref_dec(t2 + off, c2 + off, sk2 + off);
        if (memcmp(t1 + off, t2 + off, SS_BYTES) != 0) {
            fprintf(stderr, "CORRUPT DEC MISMATCH trial=%d\n", trial);
            return 1;
        }
    }
    free(pk1); free(pk2); free(sk1); free(sk2); free(c1); free(c2); free(k1); free(k2); free(t1); free(t2);
    return 0;
}
"""

SUPERCOP_SHIMS_C = r"""
#include <stdint.h>
#include <string.h>
#include <x86intrin.h>

extern void randombytes_callback(const unsigned char *, unsigned long long);

long long cpucycles(void) { return (long long)__rdtsc(); }
long long cpucycles_persecond(void) { return 2000000000LL; }
void kernelrandombytes(unsigned char *x, unsigned long long xlen) {
    memset(x, 0x42, (size_t)xlen);
}

/* Official SUPERCOP knownrandombytes backed by crypto_rng/chacha20/ref */
static inline uint32_t rotl32(uint32_t v, int c) { return (v << c) | (v >> (32 - c)); }
static inline uint32_t load32_le(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline void store32_le(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)v; p[1] = (unsigned char)(v >> 8);
    p[2] = (unsigned char)(v >> 16); p[3] = (unsigned char)(v >> 24);
}
#define QR(a,b,c,d) do { \
    a += b; d = rotl32(d ^ a, 16); \
    c += d; b = rotl32(b ^ c, 12); \
    a += b; d = rotl32(d ^ a, 8);  \
    c += d; b = rotl32(b ^ c, 7);  \
} while (0)

static void chacha20_block(unsigned char out[64], const uint32_t in[16]) {
    uint32_t x[16];
    int i;
    for (i = 0; i < 16; i++) x[i] = in[i];
    for (i = 0; i < 10; i++) {
        QR(x[0], x[4], x[8],  x[12]);
        QR(x[1], x[5], x[9],  x[13]);
        QR(x[2], x[6], x[10], x[14]);
        QR(x[3], x[7], x[11], x[15]);
        QR(x[0], x[5], x[10], x[15]);
        QR(x[1], x[6], x[11], x[12]);
        QR(x[2], x[7], x[8],  x[13]);
        QR(x[3], x[4], x[9],  x[14]);
    }
    for (i = 0; i < 16; i++) store32_le(out + 4 * i, x[i] + in[i]);
}

static void crypto_rng_chacha20(unsigned char r[736], unsigned char n[32], const unsigned char g[32]) {
    uint32_t st[16];
    unsigned char buf[768];
    int b;
    st[0] = 0x61707865u; st[1] = 0x3320646eu; st[2] = 0x79622d32u; st[3] = 0x6b206574u;
    for (b = 0; b < 8; b++) st[4 + b] = load32_le(g + 4 * b);
    st[12] = 0; st[13] = 0; st[14] = 0; st[15] = 0;
    for (b = 0; b < 12; b++) {
        chacha20_block(buf + 64 * b, st);
        st[12]++;
        if (st[12] == 0) st[13]++;
    }
    memcpy(n, buf, 32);
    memcpy(r, buf + 32, 736);
}

static unsigned char rng_g[32];
static unsigned char rng_r[736];
static unsigned long long rng_pos = 736;

void randombytes(unsigned char *x, unsigned long long xlen) {
    unsigned char *orig = x;
    unsigned long long orig_len = xlen;
    while (xlen > 0) {
        unsigned long long ready;
        if (rng_pos == 736) {
            while (xlen > 736) {
                crypto_rng_chacha20(x, rng_g, rng_g);
                x += 736;
                xlen -= 736;
            }
            if (xlen == 0) break;
            crypto_rng_chacha20(rng_r, rng_g, rng_g);
            rng_pos = 0;
        }
        ready = 736 - rng_pos;
        if (xlen < ready) ready = xlen;
        memcpy(x, rng_r + rng_pos, (size_t)ready);
        memset(rng_r + rng_pos, 0, (size_t)ready);
        x += ready;
        xlen -= ready;
        rng_pos += ready;
    }
    randombytes_callback(orig, orig_len);
}
"""


def run(cmd: list[str], cwd: pathlib.Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def extract_supercop_try(tarball: pathlib.Path, dst: pathlib.Path) -> None:
    members = [
        "supercop-20261216/try-anything.c",
        "supercop-20261216/crypto_kem/try.c",
        "supercop-20261216/test-loops.inc",
        "supercop-20261216/test-more.inc",
    ]
    with tarfile.open(tarball, "r:xz") as tf:
        for m in members:
            try:
                ti = tf.getmember(m)
            except KeyError:
                continue
            f = tf.extractfile(ti)
            assert f is not None
            out = dst / pathlib.Path(m).name
            out.write_bytes(f.read())
    # If test-loops.inc or test-more.inc wasn't in tarball, create empty stubs if needed
    for inc in ("test-loops.inc", "test-more.inc"):
        if not (dst / inc).exists():
            (dst / inc).write_text("")


def resolve_ref_src(ref_root: pathlib.Path) -> pathlib.Path:
    if (ref_root / "src" / "crypto_kem").is_dir():
        return ref_root / "src"
    if (ref_root / "crypto_kem").is_dir():
        return ref_root
    raise RuntimeError(f"Could not find crypto_kem/ under {ref_root}")


def build_ref_objects(
    cc: str, ref_root: pathlib.Path, param: str, td: pathlib.Path,
    opt: str, ns_prefix: str
) -> list[pathlib.Path]:
    """Compile SUPERCOP reference mceliece*/avx + shake256 + bitwrite16 + crypto_sort into .o files."""
    ref_src = resolve_ref_src(ref_root)
    rdir = ref_src / "crypto_kem" / param / "avx"
    inc = td / f"ref_inc_{param}_{ns_prefix}"
    inc.mkdir(parents=True, exist_ok=True)
    (inc / "crypto_kem.h").write_text(
        '#include "api.h"\n'
        f"#define CRYPTO_NAMESPACE(s) {ns_prefix}_##s\n"
        f"#define CRYPTO_SHARED_NAMESPACE(s) {ns_prefix}_##s\n"
        f"#define _CRYPTO_SHARED_NAMESPACE(s) _{ns_prefix}_##s\n"
        f"#define crypto_kem_keypair {ns_prefix}_keypair\n"
        f"#define crypto_kem_enc {ns_prefix}_enc\n"
        f"#define crypto_kem_dec {ns_prefix}_dec\n"
        "int crypto_kem_keypair(unsigned char *, unsigned char *);\n"
        "int crypto_kem_enc(unsigned char *, unsigned char *, const unsigned char *);\n"
        "int crypto_kem_dec(unsigned char *, const unsigned char *, const unsigned char *);\n"
    )
    (inc / "crypto_xof_shake256.h").write_text(
        "int crypto_xof_shake256(unsigned char *, long long, const unsigned char *, long long);\n"
    )
    (inc / "crypto_xof_bitwrite16.h").write_text(
        "int crypto_xof_bitwrite16(unsigned char *, long long, const unsigned char *, long long);\n"
    )
    (inc / "crypto_sort_int32.h").write_text("void crypto_sort_int32(void *, long long);\n")
    (inc / "crypto_sort_int64.h").write_text("void crypto_sort_int64(void *, long long);\n")
    (inc / "crypto_declassify.h").write_text("void crypto_declassify(const void *, unsigned long long);\n")

    objs: list[pathlib.Path] = []
    common_flags = [
        cc, opt, "-mavx2", "-mpopcnt", "-mbmi", "-mbmi2",
        "-I", str(inc),
        "-I", str(rdir),
        "-I", str(ref_src / "include"),
        "-I", str(ref_src / "cryptoint"),
        "-include", str(inc / "crypto_kem.h"),
        "-DCRYPTO_ALIGN(x)=__attribute__((aligned(x)))",
    ]
    for src in sorted(list(rdir.glob("*.c")) + list(rdir.glob("*.S"))):
        obj = td / f"{ns_prefix}_{param}_{src.name}.o"
        if src.suffix == ".S":
            cmd = [
                cc, opt, "-I", str(inc), "-I", str(rdir), "-I", str(ref_src / "include"),
                f"-DCRYPTO_NAMESPACE(s)={ns_prefix}_##s",
                f"-D_CRYPTO_NAMESPACE(s)=_{ns_prefix}_##s",
                f"-DCRYPTO_SHARED_NAMESPACE(s)={ns_prefix}_##s",
                f"-D_CRYPTO_SHARED_NAMESPACE(s)=_{ns_prefix}_##s",
                "-c", str(src), "-o", str(obj),
            ]
        else:
            cmd = [*common_flags, "-c", str(src), "-o", str(obj)]
        res = run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"ref compile failed {param} {src.name}:\n{res.stderr}")
        objs.append(obj)
    return objs


def build_support_objects(cc: str, ref_root: pathlib.Path, td: pathlib.Path,
                          ttsort_lib: pathlib.Path | None = None) -> list[pathlib.Path]:
    """Compile shake256, bitwrite16/64, crypto_sort int32/int64 (SUPERCOP 2026avx2 or libttsort.a), cryptoint optblockers."""
    ref_src = resolve_ref_src(ref_root)
    objs: list[pathlib.Path] = []
    inc = td / "supp_inc"
    inc.mkdir(parents=True, exist_ok=True)
    (inc / "crypto_xof.h").write_text("")
    (inc / "crypto_sort.h").write_text("")
    base_inc = [
        "-I", str(inc),
        "-I", str(ref_src / "include"),
        "-I", str(ref_src / "cryptoint"),
    ]
    # shake256 (prefer fast unrollround, fallback to tweet)
    o_sh = td / "shake256.o"
    sh_dir = ref_src / "crypto_xof/shake256/unrollround"
    if not (sh_dir / "shake256.c").is_file():
        sh_dir = ref_src / "crypto_xof/shake256/tweet"
    r = run([cc, "-O3", *base_inc, "-I", str(sh_dir), "-Dcrypto_xof=crypto_xof_shake256",
             "-c", str(sh_dir / "shake256.c"), "-o", str(o_sh)])
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    objs.append(o_sh)

    # bitwrite16
    o_bw = td / "bitwrite16.o"
    r = run([cc, "-O3", *base_inc, "-Dcrypto_xof=crypto_xof_bitwrite16",
             "-c", str(ref_src / "crypto_xof/bitwrite16/64/write.c"), "-o", str(o_bw)])
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    objs.append(o_bw)

    # crypto_sort int32 and int64
    if ttsort_lib is not None:
        shim = td / "ttsort_sort_shim.c"
        shim.write_text(
            "#include <stdint.h>\n"
            "extern void ttsort_int32(int32_t *a, long long n);\n"
            "extern void ttsort_int64(int64_t *a, long long n);\n"
            "void crypto_sort_int32(void *x, long long n) { if (n > 1) ttsort_int32((int32_t *)x, n); }\n"
            "void crypto_sort_int64(void *x, long long n) { if (n > 1) ttsort_int64((int64_t *)x, n); }\n"
        )
        o_sh_s = td / "ttsort_sort_shim.o"
        r = run([cc, "-O3", "-c", str(shim), "-o", str(o_sh_s)])
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        objs.append(o_sh_s)
        objs.append(ttsort_lib)
    else:
        for bits in ("int32", "int64"):
            sdir = ref_src / "crypto_sort" / bits
            chosen = None
            for cand in ("2026avx2", "avx2", "portable4", "portable3", "portable2", "portable1", "useint32"):
                if (sdir / cand).is_dir():
                    chosen = sdir / cand
                    break
            if chosen is None:
                chosen = sorted(p for p in sdir.iterdir() if p.is_dir())[0]
            extra_isa = ["-mavx2"] if "avx2" in chosen.name else []
            for cf in sorted(chosen.glob("*.c")):
                o = td / f"sort_{bits}_{cf.stem}.o"
                r = run([cc, "-O3", *extra_isa, *base_inc, "-I", str(chosen),
                         f"-Dcrypto_sort=crypto_sort_{bits}",
                         f"-DCRYPTO_NAMESPACE(s)=scsort_{bits}_##s",
                         "-c", str(cf), "-o", str(o)])
                if r.returncode != 0:
                    raise RuntimeError(f"sort {bits} {cf}:\n{r.stderr}")
                objs.append(o)

    # cryptoint optblockers (exclude template intN/uintN)
    for ob in sorted((ref_src / "cryptoint").glob("*_optblocker.c")):
        if "N_optblocker" in ob.name:
            continue
        o = td / f"{ob.stem}.o"
        r = run([cc, "-O3", *base_inc, "-c", str(ob), "-o", str(o)])
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        objs.append(o)

    return objs


def build_avx512_objects(
    cc: str, kem_root: pathlib.Path, param: str, td: pathlib.Path, opt: str,
    kp_sym: str, enc_sym: str, dec_sym: str, ns_prefix: str
) -> list[pathlib.Path]:
    pdir = kem_root / param / "avx512"
    inc = td / f"avx512_inc_{param}_{opt.lstrip('-')}_{ns_prefix}"
    inc.mkdir(parents=True, exist_ok=True)
    (inc / "crypto_kem.h").write_text(
        '#include "api.h"\n'
        f"#define CRYPTO_NAMESPACE(s) {ns_prefix}_##s\n"
        f"#define crypto_kem_keypair {kp_sym}\n"
        f"#define crypto_kem_enc {enc_sym}\n"
        f"#define crypto_kem_dec {dec_sym}\n"
        f"#define crypto_kem_PUBLICKEYBYTES CRYPTO_PUBLICKEYBYTES\n"
        f"#define crypto_kem_SECRETKEYBYTES CRYPTO_SECRETKEYBYTES\n"
        f"#define crypto_kem_CIPHERTEXTBYTES CRYPTO_CIPHERTEXTBYTES\n"
        f"#define crypto_kem_BYTES CRYPTO_BYTES\n"
        f'#define crypto_kem_IMPLEMENTATION "{param}/avx512"\n'
        "int crypto_kem_keypair(unsigned char *, unsigned char *);\n"
        "int crypto_kem_enc(unsigned char *, unsigned char *, const unsigned char *);\n"
        "int crypto_kem_dec(unsigned char *, const unsigned char *, const unsigned char *);\n"
    )
    (inc / "crypto_xof_shake256.h").write_text(
        "int crypto_xof_shake256(unsigned char *, long long, const unsigned char *, long long);\n"
    )
    (inc / "crypto_sort_int32.h").write_text("void crypto_sort_int32(void *, long long);\n")
    (inc / "crypto_sort_int64.h").write_text("void crypto_sort_int64(void *, long long);\n")
    (inc / "crypto_declassify.h").write_text("void crypto_declassify(const void *, unsigned long long);\n")
    (inc / "randombytes.h").write_text("void randombytes(unsigned char *, unsigned long long);\n")

    objs: list[pathlib.Path] = []
    isa = ["-mavx512f", "-mavx512vl", "-mavx512dq", "-mavx512bw", "-mavx2", "-mbmi2", "-mpopcnt"]
    for cf in sorted(pdir.glob("*.c")):
        obj = td / f"{ns_prefix}_{param}_{opt.lstrip('-')}_{cf.stem}.o"
        cmd = [
            cc, opt, "-std=c99",
            "-Wall", "-Wextra", "-Werror", *isa,
            "-I", str(inc), "-I", str(pdir),
            "-c", str(cf), "-o", str(obj),
        ]
        res = run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"avx512 compile failed {param} {opt} {cf.name}:\n{res.stderr}")
        objs.append(obj)
    return objs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kem-root", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parent.parent / "crypto_kem")
    ap.add_argument("--ref-root", type=pathlib.Path, default=pathlib.Path("/tmp/supercop-l2-ref"))
    ap.add_argument("--cc", default=os.environ.get("CC", "gcc"))
    ap.add_argument("--params", default=",".join(PARAMS))
    ap.add_argument("--skip-big", action="store_true")
    ap.add_argument("--only-big", action="store_true")
    ap.add_argument("--skip-kat", action="store_true")
    ap.add_argument("--runner", default="", help="Optional runner prefix e.g. 'qemu-x86_64 -cpu max'")
    ap.add_argument("--try-dir", type=pathlib.Path, default=None, help="Pre-extracted try-anything.c/try.c dir")
    args = ap.parse_args()
    runner_cmd = args.runner.split() if args.runner.strip() else []

    params = [p.strip() for p in args.params.split(",") if p.strip()]
    with tempfile.TemporaryDirectory(prefix="mc512-kat-") as td_s:
        td = pathlib.Path(td_s)
        ref_src = resolve_ref_src(args.ref_root)
        supp_objs = build_support_objects(args.cc, args.ref_root, td)
        try_dir = td / "supercop_try"
        try_dir.mkdir()
        if args.try_dir is not None:
            for f in args.try_dir.iterdir():
                if f.is_file():
                    shutil.copy2(f, try_dir / f.name)
            for inc in ("test-loops.inc", "test-more.inc"):
                if not (try_dir / inc).exists():
                    (try_dir / inc).write_text("")
        elif (ref_src / "try-anything.c").is_file() and (ref_src / "crypto_kem" / "try.c").is_file():
            shutil.copy2(ref_src / "try-anything.c", try_dir / "try-anything.c")
            shutil.copy2(ref_src / "crypto_kem" / "try.c", try_dir / "try.c")
            for inc in ("test-loops.inc", "test-more.inc"):
                if (ref_src / inc).is_file():
                    shutil.copy2(ref_src / inc, try_dir / inc)
                else:
                    (try_dir / inc).write_text("")
        else:
            extract_supercop_try(args.ref_root / "supercop-20261216.tar.xz", try_dir)
        (try_dir / "cpucycles.h").write_text(
            "extern long long cpucycles(void);\nextern long long cpucycles_persecond(void);\n"
        )
        shim_c = try_dir / "shims.c"
        shim_src = SUPERCOP_SHIMS_C
        if runner_cmd:
            shim_src += "\nint setrlimit(int r, const void *p) { (void)r; (void)p; return 0; }\n"
        shim_c.write_text(shim_src)
        shim_o = td / "shims.o"
        r = run([args.cc, "-O3", "-c", str(shim_c), "-o", str(shim_o)])
        if r.returncode != 0:
            raise RuntimeError(r.stderr)

        kat_c = td / "kat_driver.c"
        kat_c.write_text(KAT_DRIVER_C)

        for param in params:
            print(f"=== {param} ===", flush=True)
            ref_objs = build_ref_objects(args.cc, args.ref_root, param, td, "-O3", "ref")
            avx512_o3 = build_avx512_objects(
                args.cc, args.kem_root, param, td, "-O3",
                "avx512_keypair", "avx512_enc", "avx512_dec", "avx512kat"
            )
            # Parse api.h sizes
            api = (args.kem_root / param / "avx512" / "api.h").read_text()
            defs = {}
            for line in api.splitlines():
                parts = line.split()
                if len(parts) == 3 and parts[0] == "#define":
                    defs[parts[1]] = parts[2]

            # 1. Bit-exact KAT parity vs SUPERCOP avx
            if not args.skip_kat:
                kat_exe = td / f"kat_{param}"
                r = run([
                    args.cc, "-O3",
                    f"-DPK_BYTES={defs['CRYPTO_PUBLICKEYBYTES']}",
                    f"-DSK_BYTES={defs['CRYPTO_SECRETKEYBYTES']}",
                    f"-DCT_BYTES={defs['CRYPTO_CIPHERTEXTBYTES']}",
                    f"-DSS_BYTES={defs['CRYPTO_BYTES']}",
                    str(kat_c), *(str(o) for o in avx512_o3), *(str(o) for o in ref_objs), *(str(o) for o in supp_objs),
                    "-o", str(kat_exe),
                ])
                if r.returncode != 0:
                    print(f"FAIL [kat-link] {param}:\n{r.stderr}", file=sys.stderr)
                    return 1
                r = run([*runner_cmd, str(kat_exe)])
                if r.returncode != 0:
                    print(f"FAIL [kat-run] {param}:\n{r.stdout}{r.stderr}", file=sys.stderr)
                    return 1
                print(f"  PASS [kat-parity]: 8/8 bit-exact keypair/enc/dec/corrupt vs SUPERCOP avx (aligned + unaligned)", flush=True)

            # 2. Official SUPERCOP checksumsmall (-O3, -Os) and checksumbig (-O3)
            exp_small = (ref_src / "crypto_kem" / param / "checksumsmall").read_text().strip()
            exp_big   = (ref_src / "crypto_kem" / param / "checksumbig").read_text().strip()

            if args.only_big:
                checks = [("-O3", "big", [], exp_big)]
            else:
                checks = [("-O3", "small", ["-DSMALL"], exp_small), ("-Os", "small", ["-DSMALL"], exp_small)]
                if not args.skip_big:
                    checks.append(("-O3", "big", [], exp_big))

            for opt, kind, extra_defs, expected in checks:
                sc_objs = build_avx512_objects(
                    args.cc, args.kem_root, param, td, opt,
                    "crypto_kem_keypair", "crypto_kem_enc", "crypto_kem_dec", f"sc_{kind}_{opt.lstrip('-')}"
                )
                inc_dir = td / f"avx512_inc_{param}_{opt.lstrip('-')}_sc_{kind}_{opt.lstrip('-')}"
                exe = td / f"try_{param}_{kind}_{opt.lstrip('-')}"
                r = run([
                    args.cc, opt, *extra_defs,
                    "-I", str(inc_dir),
                    "-I", str(args.kem_root / param / "avx512"),
                    "-I", str(try_dir),
                    "-I", str(ref_src / "include"),
                    "-I", str(ref_src / "cryptoint"),
                    str(try_dir / "try-anything.c"),
                    str(try_dir / "try.c"),
                    str(shim_o),
                    *(str(o) for o in sc_objs),
                    *(str(o) for o in supp_objs),
                    "-o", str(exe),
                ])
                if r.returncode != 0:
                    print(f"FAIL [try-link] {param} {kind} {opt}:\n{r.stderr}", file=sys.stderr)
                    return 1
                r = run([*runner_cmd, str(exe)])
                if r.returncode != 0:
                    print(f"FAIL [try-run] {param} {kind} {opt}:\n{r.stdout}{r.stderr}", file=sys.stderr)
                    return 1
                got = r.stdout.strip().split()[0]
                if got != expected:
                    print(f"FAIL [checksum{kind} {opt}] {param}: got {got} != expected {expected}", file=sys.stderr)
                    return 1
                print(f"  PASS [checksum{kind} {opt}]: {got}", flush=True)

    print("ALL KAT & OFFICIAL SUPERCOP CHECKSUMS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
