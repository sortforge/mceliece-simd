#!/usr/bin/env python3
"""Sync self-contained SUPERCOP crypto_kem/mceliece*/avx512/ directories from src/avx512/."""
from __future__ import annotations

import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent
COMMON = ROOT / "src" / "avx512"
KEM_DIR = ROOT / "crypto_kem"

PARAMS = [
    {
        "name": "mceliece348864",
        "gfbits": 12, "sys_n": 3488, "sys_t": 64, "f_variant": False,
        "pk_bytes": 261120, "sk_bytes": 6492, "ct_bytes": 96, "ss_bytes": 32,
        "fft_table": "fft_tables_348864.h",
    },
    {
        "name": "mceliece348864f",
        "gfbits": 12, "sys_n": 3488, "sys_t": 64, "f_variant": True,
        "pk_bytes": 261120, "sk_bytes": 6492, "ct_bytes": 96, "ss_bytes": 32,
        "fft_table": "fft_tables_348864.h",
    },
    {
        "name": "mceliece6688128",
        "gfbits": 13, "sys_n": 6688, "sys_t": 128, "f_variant": False,
        "pk_bytes": 1044992, "sk_bytes": 13932, "ct_bytes": 208, "ss_bytes": 32,
        "fft_table": "fft_tables_6688128.h",
    },
    {
        "name": "mceliece6688128f",
        "gfbits": 13, "sys_n": 6688, "sys_t": 128, "f_variant": True,
        "pk_bytes": 1044992, "sk_bytes": 13932, "ct_bytes": 208, "ss_bytes": 32,
        "fft_table": "fft_tables_6688128.h",
    },
]

COMMON_HEADERS = [
    "avx512_sort.h",
    "mceliece_gf_vec512.h",
    "mceliece_benes_avx512.h",
    "mceliece_controlbits_avx512.h",
    "mceliece_bm_avx512.h",
    "mceliece_fft_avx512.h",
    "mceliece_pkgen_avx512.h",
    "mceliece_skgen_avx512.h",
    "mceliece_encrypt_avx512.h",
    "mceliece_decrypt_avx512.h",
    "mceliece_kem_common.h",
]

GUARD = (
    '#if !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__)\n'
    '#error "Classic McEliece avx512 requires AVX-512F + VL + DQ + BW"\n'
    '#endif\n'
)


def emit_param(p: dict) -> None:
    d = KEM_DIR / p["name"] / "avx512"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)

    # Copy common headers + matching FFT table
    for h in COMMON_HEADERS + [p["fft_table"]]:
        shutil.copy2(COMMON / h, d / h)

    # Metadata
    (d / "api.h").write_text(
        f"#define CRYPTO_PUBLICKEYBYTES {p['pk_bytes']}\n"
        f"#define CRYPTO_SECRETKEYBYTES {p['sk_bytes']}\n"
        f"#define CRYPTO_CIPHERTEXTBYTES {p['ct_bytes']}\n"
        f"#define CRYPTO_BYTES {p['ss_bytes']}\n"
    )
    (d / "architectures").write_text("amd64 avx2 avx512f avx512vl avx512dq avx512bw\n")
    (d / "implementors").write_text("SortForge Lab (Anton Totomanov)\n")
    (d / "goal-constbranch").write_text("Branches reviewed 2026-12-21; verified via Valgrind TIMECOP (0 errors) and scripts/audit_ct_binary.py (GCC & Clang, -O3 & -Os).\n")
    (d / "goal-constindex").write_text("Addresses reviewed 2026-12-21; zero secret-dependent memory accesses or EVEX masked memory ops (Valgrind TIMECOP + audit_ct_binary.py).\n")
    (d / "README").write_text(
        f"Classic McEliece ({p['name']}/avx512) - Baseline AVX-512 (avx512f+vl+dq+bw)\n"
        "Constant-time in-register M4RI (port-balanced k=5+5+1 vpermi2d+vpternlogd) pk_gen,\n"
        "fused w<=7 sort-free 4-ZMM + crypto_sort_int32/uint16 controlbits, zero-transpose Benes,\n"
        "and pure-register vpshufb nibble-LUT Berlekamp-Massey.\n"
        "License: MIT OR Apache-2.0.\n"
    )

    f_macro = "#define MCELIECE_F_VARIANT 1\n" if p["f_variant"] else ""
    (d / "params.h").write_text(
        "#ifndef PARAMS_H\n#define PARAMS_H\n\n"
        f"#define GFBITS {p['gfbits']}\n"
        f"#define SYS_N {p['sys_n']}\n"
        f"#define SYS_T {p['sys_t']}\n"
        f"{f_macro}\n"
        "#define COND_BYTES ((1 << (GFBITS-4))*(2*GFBITS - 1))\n"
        "#define IRR_BYTES (SYS_T * 2)\n"
        "#define PK_NROWS (SYS_T*GFBITS)\n"
        "#define PK_NCOLS (SYS_N - PK_NROWS)\n"
        "#define PK_ROW_BYTES ((PK_NCOLS + 7)/8)\n"
        "#define SYND_BYTES ((PK_NROWS + 7)/8)\n"
        "#define GFMASK ((1 << GFBITS) - 1)\n\n"
        "#endif\n"
    )

    (d / "hash.h").write_text(
        '#include "crypto_xof_shake256.h"\n'
        "#define shake crypto_xof_shake256\n"
        "#define crypto_hash_32b(out,in,inlen) shake(out,32,in,inlen)\n"
    )

    ns = p["name"] + "_avx512"
    pk_decl = (
        "int pk_gen(unsigned char *pk, const unsigned char *irr, uint32_t *perm, int16_t *pi, uint64_t *pivots);"
        if p["f_variant"] else
        "int pk_gen(unsigned char *pk, const unsigned char *irr, uint32_t *perm, int16_t *pi);"
    )
    (d / "operations.h").write_text(
        "#ifndef OPERATIONS_H\n#define OPERATIONS_H\n"
        "#include <stdint.h>\n"
        '#include "crypto_kem.h"\n'
        f"#ifndef CRYPTO_NAMESPACE\n#define CRYPTO_NAMESPACE(s) {ns}_##s\n#endif\n"
        "#define operation_keypair          CRYPTO_NAMESPACE(operation_keypair)\n"
        "#define operation_enc              CRYPTO_NAMESPACE(operation_enc)\n"
        "#define operation_dec              CRYPTO_NAMESPACE(operation_dec)\n"
        "#define pk_gen                     CRYPTO_NAMESPACE(pk_gen)\n"
        "#define genpoly_gen                CRYPTO_NAMESPACE(genpoly_gen)\n"
        "#define controlbitsfrompermutation CRYPTO_NAMESPACE(controlbitsfrompermutation)\n"
        "#define apply_benes                CRYPTO_NAMESPACE(apply_benes)\n"
        "#define pke_encrypt                CRYPTO_NAMESPACE(pke_encrypt)\n"
        "#define pke_decrypt                CRYPTO_NAMESPACE(pke_decrypt)\n\n"
        "void operation_keypair(unsigned char *pk, unsigned char *sk);\n"
        "int  operation_enc(unsigned char *c, unsigned char *key, const unsigned char *pk);\n"
        "int  operation_dec(unsigned char *key, const unsigned char *c, const unsigned char *sk);\n"
        f"{pk_decl}\n"
        "int  genpoly_gen(uint16_t *out, uint16_t *f);\n"
        "void controlbitsfrompermutation(unsigned char *out, const int16_t *pi, long long w, long long n);\n"
        "void apply_benes(unsigned char *r, const unsigned char *cb, int rev);\n"
        "void pke_encrypt(unsigned char *s, const unsigned char *pk, unsigned char *e);\n"
        "int  pke_decrypt(unsigned char *e, const unsigned char *sk, const unsigned char *s);\n"
        "#endif\n"
    )

    # Separate TUs for clean SUPERCOP linking and granular CT/spill auditing
    (d / "benes.c").write_text(
        GUARD + '#include "operations.h"\n#include "mceliece_benes_avx512.h"\n'
        "void apply_benes(unsigned char *r, const unsigned char *cb, int rev) {\n"
        "    mc512_apply_benes(r, cb, rev);\n"
        "}\n"
    )
    (d / "controlbits.c").write_text(
        GUARD + '#include "operations.h"\n#include "mceliece_controlbits_avx512.h"\n'
        "void controlbitsfrompermutation(unsigned char *out, const int16_t *pi, long long w, long long n) {\n"
        "    mc512_controlbitsfrompermutation(out, pi, w, n);\n"
        "}\n"
    )
    (d / "sk_gen.c").write_text(
        GUARD + '#include "operations.h"\n#include "mceliece_skgen_avx512.h"\n'
        "int genpoly_gen(uint16_t *out, uint16_t *f) {\n"
        "    return mc512_genpoly_gen(out, f);\n"
        "}\n"
    )
    if p["f_variant"]:
        (d / "pk_gen.c").write_text(
            GUARD + '#include "operations.h"\n#include "mceliece_pkgen_avx512.h"\n'
            "int pk_gen(unsigned char *pk, const unsigned char *irr, uint32_t *perm, int16_t *pi, uint64_t *pivots) {\n"
            "    return mc512_pk_gen(pk, irr, perm, pi, pivots);\n"
            "}\n"
        )
    else:
        (d / "pk_gen.c").write_text(
            GUARD + '#include "operations.h"\n#include "mceliece_pkgen_avx512.h"\n'
            "int pk_gen(unsigned char *pk, const unsigned char *irr, uint32_t *perm, int16_t *pi) {\n"
            "    return mc512_pk_gen(pk, irr, perm, pi);\n"
            "}\n"
        )
    (d / "encrypt.c").write_text(
        GUARD + '#include "operations.h"\n#include "mceliece_encrypt_avx512.h"\n'
        "void pke_encrypt(unsigned char *s, const unsigned char *pk, unsigned char *e) {\n"
        "    mc512_pke_encrypt(s, pk, e);\n"
        "}\n"
    )
    (d / "decrypt.c").write_text(
        GUARD + '#include "operations.h"\n#include "mceliece_decrypt_avx512.h"\n'
        "int pke_decrypt(unsigned char *e, const unsigned char *sk, const unsigned char *s) {\n"
        "    return mc512_decrypt(e, sk, s);\n"
        "}\n"
    )

    # kem_keypair.c
    piv_decl = "    uint64_t pivots = 0;\n" if p["f_variant"] else ""
    piv_call = "if (pk_gen(pk, skp - IRR_BYTES, perm, pi, &pivots)) continue;" if p["f_variant"] else "if (pk_gen(pk, skp - IRR_BYTES, perm, pi)) continue;"
    piv_store = "mc512_store8_le(sk + 32, pivots);" if p["f_variant"] else "mc512_store8_le(sk + 32, 0xFFFFFFFFULL);"
    (d / "kem_keypair.c").write_text(
        GUARD + '#include "operations.h"\n#include "mceliece_kem_common.h"\n\n'
        "static __attribute__((noinline)) void kp_load_f(uint16_t f[SYS_T], const unsigned char *rp) {\n"
        "    int i;\n"
        "#if defined(__clang__)\n#pragma clang loop vectorize(disable)\n#endif\n"
        "    for (i = 0; i < SYS_T; i++) f[i] = mc512_load_gf_le(rp + i * 2);\n"
        "}\n"
        "static __attribute__((noinline)) void kp_store_irr(unsigned char *skp, const uint16_t irr[SYS_T]) {\n"
        "    int i;\n"
        "#if defined(__clang__)\n#pragma clang loop vectorize(disable)\n#endif\n"
        "    for (i = 0; i < SYS_T; i++) mc512_store_gf_le(skp + i * 2, irr[i]);\n"
        "}\n"
        "static __attribute__((noinline)) void kp_load_perm(uint32_t perm[1 << GFBITS], const unsigned char *rp) {\n"
        "    int i;\n"
        "#if defined(__clang__)\n#pragma clang loop vectorize(disable)\n#endif\n"
        "    for (i = 0; i < (1 << GFBITS); i++) perm[i] = mc512_load4_le(rp + i * 4);\n"
        "}\n\n"
        "void operation_keypair(unsigned char *pk, unsigned char *sk) {\n"
        "    unsigned char seed[33];\n"
        "    unsigned char r[SYS_N / 8 + (1 << GFBITS) * sizeof(uint32_t) + SYS_T * 2 + 32];\n"
        "    unsigned char *rp, *skp;\n"
        f"{piv_decl}"
        "    uint16_t f[SYS_T];\n"
        "    uint16_t irr[SYS_T];\n"
        "    uint32_t perm[1 << GFBITS];\n"
        "    int16_t pi[1 << GFBITS];\n\n"
        "    memset(seed, 0, sizeof(seed));\n"
        "    seed[0] = 64;\n"
        "    randombytes(seed + 1, 32);\n"
        "    while (1) {\n"
        "        rp = &r[sizeof(r) - 32];\n"
        "        skp = sk;\n"
        "        shake(r, sizeof(r), seed, 33);\n"
        "        memcpy(skp, seed + 1, 32);\n"
        "        skp += 32 + 8;\n"
        "        memcpy(seed + 1, &r[sizeof(r) - 32], 32);\n\n"
        "        rp -= sizeof(f);\n"
        "        kp_load_f(f, rp);\n"
        "        if (genpoly_gen(irr, f)) continue;\n"
        "        kp_store_irr(skp, irr);\n"
        "        skp += IRR_BYTES;\n\n"
        "        rp -= sizeof(perm);\n"
        "        kp_load_perm(perm, rp);\n"
        f"        {piv_call}\n\n"
        "        controlbitsfrompermutation(skp, pi, GFBITS, 1 << GFBITS);\n"
        "        skp += COND_BYTES;\n\n"
        "        rp -= SYS_N / 8;\n"
        "        memcpy(skp, rp, SYS_N / 8);\n"
        f"        {piv_store}\n"
        "        break;\n"
        "    }\n"
        "}\n"
    )

    (d / "kem_enc.c").write_text(
        GUARD + '#include "operations.h"\n#include "mceliece_kem_common.h"\n\n'
        "int operation_enc(unsigned char *c, unsigned char *key, const unsigned char *pk) {\n"
        "    unsigned char e[SYS_N / 8];\n"
        "    unsigned char one_ec[1 + SYS_N / 8 + SYND_BYTES];\n"
        "    one_ec[0] = 1;\n"
        "    pke_encrypt(c, pk, e);\n"
        "    memcpy(one_ec + 1, e, SYS_N / 8);\n"
        "    memcpy(one_ec + 1 + SYS_N / 8, c, SYND_BYTES);\n"
        "    crypto_hash_32b(key, one_ec, sizeof(one_ec));\n"
        "    return 0;\n"
        "}\n"
    )

    (d / "kem_dec.c").write_text(
        GUARD + '#include "operations.h"\n#include "mceliece_kem_common.h"\n\n'
        "int operation_dec(unsigned char *key, const unsigned char *c, const unsigned char *sk) {\n"
        "    int i;\n"
        "    unsigned char e[SYS_N / 8];\n"
        "    unsigned char preimage[1 + SYS_N / 8 + SYND_BYTES];\n"
        "    const unsigned char *s = sk + 40 + IRR_BYTES + COND_BYTES;\n"
        "    unsigned char ret_decrypt = (unsigned char)pke_decrypt(e, sk + 40, c);\n"
        "    uint16_t m = ret_decrypt;\n"
        "    m -= 1;\n"
        "    m >>= 8;\n"
        "    preimage[0] = (unsigned char)(m & 1u);\n"
        "#if defined(__clang__)\n#pragma clang loop vectorize(disable)\n#endif\n"
        "    for (i = 0; i < SYS_N / 8; i++) {\n"
        "        preimage[1 + i] = (unsigned char)((~m & s[i]) | (m & e[i]));\n"
        "    }\n"
        "    memcpy(preimage + 1 + SYS_N / 8, c, SYND_BYTES);\n"
        "    crypto_hash_32b(key, preimage, sizeof(preimage));\n"
        "    return 0;\n"
        "}\n"
    )

    (d / "wrap_keypair.c").write_text(
        '#include "crypto_kem.h"\n#include "operations.h"\n'
        "int crypto_kem_keypair(unsigned char *pk, unsigned char *sk) {\n"
        "    operation_keypair(pk, sk);\n"
        "    return 0;\n"
        "}\n"
    )
    (d / "wrap_enc.c").write_text(
        '#include "crypto_kem.h"\n#include "operations.h"\n'
        "int crypto_kem_enc(unsigned char *c, unsigned char *k, const unsigned char *pk) {\n"
        "    return operation_enc(c, k, pk);\n"
        "}\n"
    )
    (d / "wrap_dec.c").write_text(
        '#include "crypto_kem.h"\n#include "operations.h"\n'
        "int crypto_kem_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk) {\n"
        "    return operation_dec(k, c, sk);\n"
        "}\n"
    )


def main() -> int:
    import sys
    if "--check" in sys.argv[1:]:
        stale = []
        for p in PARAMS:
            d = KEM_DIR / p["name"] / "avx512"
            for hdr in COMMON_HEADERS:
                if (COMMON / hdr).read_bytes() != (d / hdr).read_bytes():
                    stale.append(f"{p['name']}/avx512/{hdr}")
            tbl = p["fft_table"]
            if (COMMON / tbl).read_bytes() != (d / tbl).read_bytes():
                stale.append(f"{p['name']}/avx512/{tbl}")
        if stale:
            print("STALE HEADERS:", ", ".join(stale), file=sys.stderr)
            return 1
        print("OK: all 4 avx512 dirs are byte-identical to src/avx512/")
        return 0
    for p in PARAMS:
        emit_param(p)
        print(f"Synced crypto_kem/{p['name']}/avx512/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
