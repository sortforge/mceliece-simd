#!/usr/bin/env python3
"""
Cross-compile, KAT/SUPERCOP-checksum verify (under qemu-aarch64-static),
CT-audit (via scripts/audit_ct_binary.py), spill-audit, and compare static
AArch64 instruction/load/store counts for crypto_kem/mceliece*/neon
against SUPERCOP 20261216 reference vec/.

Intended to execute on a Linux host with aarch64-linux-gnu-gcc,
aarch64-linux-gnu-objdump, and qemu-aarch64-static (e.g. ephemeral Colab VM).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

PARAMS = [
    ("mceliece348864",  "261120", "6492",  "96",  "32"),
    ("mceliece348864f", "261120", "6492",  "96",  "32"),
    ("mceliece6688128", "1044992", "13932", "208", "32"),
    ("mceliece6688128f", "1044992", "13932", "208", "32"),
]

CORE_OBJ_NAMES = [
    "benes.o", "transpose.o", "controlbits.o", "ttsort_neon_i32.o",
    "vec128.o", "pk_gen.o", "fft.o", "fft_tr.o", "bm.o", "encrypt.o", "decrypt.o",
]

# Instructions that store/load 128-bit Q registers to/from sp or fp (x29)
Q_SPILL_STORE_RE = re.compile(r"^\s*(stp|str|stur)\s+q\d+.*\[(?:sp|x29)\b")
Q_SPILL_LOAD_RE  = re.compile(r"^\s*(ldp|ldr|ldur)\s+q\d+.*\[(?:sp|x29)\b")
LOAD_RE  = re.compile(r"^(ldr|ldp|ldur|ld1|ld2|ld3|ld4|ldrb|ldrh|ldrsb|ldrsh|ldrsw)\b")
STORE_RE = re.compile(r"^(str|stp|stur|st1|st2|st3|st4|strb|strh)\b")
NEON_OP_RE = re.compile(r"\bv\d+\.")
SYM_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
INSN_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s+[0-9a-fA-F]+\s+(\S+)(?:\s+(.*))?$")


def run(cmd: list[str], cwd: pathlib.Path | None = None, env: dict[str, str] | None = None,
        check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, check=check)


def write_text(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def build_support_lib(cc: str, ref_src: pathlib.Path, harness_dir: pathlib.Path,
                      build_dir: pathlib.Path, opt: str) -> tuple[pathlib.Path, list[pathlib.Path]]:
    """Build SUPERCOP support objects (cryptoint optblockers, shake256, bitwrite16,
    crypto_sort int16/int32/int64, chacha20 rng, knownrandombytes) for aarch64."""
    sup = build_dir / f"support_{opt.lstrip('-')}"
    inc = sup / "inc"
    obj_dir = sup / "obj"
    inc.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    # Copy cryptoint headers + SUPERCOP include headers
    for p in (ref_src / "cryptoint").glob("*.h"):
        shutil.copy2(p, inc / p.name)
    for p in (ref_src / "include").glob("*.h"):
        if p.is_file():
            shutil.copy2(p, inc / p.name)

    # Wrapper headers expected by SUPERCOP crypto_kem implementations
    write_text(inc / "crypto_xof_shake256.h",
               "#ifndef CRYPTO_XOF_SHAKE256_H\n#define CRYPTO_XOF_SHAKE256_H\n"
               "int crypto_xof_shake256(unsigned char *, long long, const unsigned char *, long long);\n"
               "#endif\n")
    write_text(inc / "crypto_xof_bitwrite16.h",
               "#ifndef CRYPTO_XOF_BITWRITE16_H\n#define CRYPTO_XOF_BITWRITE16_H\n"
               "int crypto_xof_bitwrite16(unsigned char *, long long, const unsigned char *, long long);\n"
               "#endif\n")
    write_text(inc / "crypto_sort_int16.h",
               "#ifndef CRYPTO_SORT_INT16_H\n#define CRYPTO_SORT_INT16_H\n"
               "void crypto_sort_int16(void *, long long);\n#endif\n")
    write_text(inc / "crypto_sort_int32.h",
               "#ifndef CRYPTO_SORT_INT32_H\n#define CRYPTO_SORT_INT32_H\n"
               "void crypto_sort_int32(void *, long long);\n#endif\n")
    write_text(inc / "crypto_sort_int64.h",
               "#ifndef CRYPTO_SORT_INT64_H\n#define CRYPTO_SORT_INT64_H\n"
               "void crypto_sort_int64(void *, long long);\n#endif\n")
    write_text(inc / "crypto_rng.h",
               "#ifndef CRYPTO_RNG_H\n#define CRYPTO_RNG_H\n"
               "#define crypto_rng_KEYBYTES 32\n"
               "#define crypto_rng_OUTPUTBYTES 736\n"
               "int crypto_rng(unsigned char *, unsigned char *, const unsigned char *);\n"
               "#endif\n")
    write_text(inc / "crypto_stream_chacha20.h",
               "#ifndef CRYPTO_STREAM_CHACHA20_H\n#define CRYPTO_STREAM_CHACHA20_H\n"
               "#define crypto_stream_chacha20_KEYBYTES 32\n"
               "#define crypto_stream_chacha20_NONCEBYTES 8\n"
               "int crypto_stream_chacha20(unsigned char *, unsigned long long, const unsigned char *, const unsigned char *);\n"
               "#endif\n")
    write_text(inc / "cpucycles.h",
               "#ifndef CPUCYCLES_H\n#define CPUCYCLES_H\n"
               "static inline long long cpucycles(void) { return 0; }\n"
               "static inline long long cpucycles_persecond(void) { return 1; }\n"
               "#endif\n")
    write_text(inc / "test-loops.inc", "")
    write_text(inc / "test-more.inc", "")

    # Stub kernelrandombytes (try-anything only calls it for 1 byte)
    krb_c = sup / "kernelrandombytes_stub.c"
    write_text(krb_c, "void kernelrandombytes(unsigned char *x, unsigned long long n) { "
                      "while (n--) *x++ = 0; }\n")

    cflags = [cc, opt, "-march=armv8-a", "-I", str(inc), "-Wno-unused-parameter"]
    objs: list[pathlib.Path] = []

    def comp(src: pathlib.Path, out_name: str, extra: list[str] | None = None) -> None:
        o = obj_dir / out_name
        cmd = cflags + (extra or []) + ["-c", str(src), "-o", str(o)]
        res = run(cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Compile failed for {src}:\n{res.stderr}")
        objs.append(o)

    # cryptoint optblockers (skip template intN/uintN)
    for c in sorted((ref_src / "cryptoint").glob("*_optblocker.c")):
        if "intN" in c.name:
            continue
        comp(c, f"ci_{c.stem}.o")

    # shake256/tweet
    shake_dir = ref_src / "crypto_xof/shake256/tweet"
    shake_inc = sup / "shake_inc"
    shake_inc.mkdir(exist_ok=True)
    write_text(shake_inc / "crypto_xof.h",
               '#include "crypto_xof_shake256.h"\n#define crypto_xof crypto_xof_shake256\n')
    for c in sorted(shake_dir.glob("*.c")):
        comp(c, f"shake_{c.stem}.o", [
            "-I", str(shake_dir), "-I", str(shake_inc),
            "-DCRYPTO_NAMESPACE(s)=shake256_tweet_##s",
        ])

    # bitwrite16/ref (needed by SUPERCOP vec/ encrypt.c)
    bw_dir = ref_src / "crypto_xof/bitwrite16/ref"
    bw_inc = sup / "bw_inc"
    bw_inc.mkdir(exist_ok=True)
    write_text(bw_inc / "crypto_xof.h",
               '#include "crypto_xof_bitwrite16.h"\n#define crypto_xof crypto_xof_bitwrite16\n')
    for c in sorted(bw_dir.glob("*.c")):
        comp(c, f"bw16_{c.stem}.o", [
            "-I", str(bw_dir), "-I", str(bw_inc),
            "-DCRYPTO_NAMESPACE(s)=bitwrite16_ref_##s",
        ])

    # crypto_sort/{int16,int32,int64}/portable4 (or ttsortneon for fast QEMU runs!)
    for prim in ("int16", "int32", "int64"):
        sdir = ref_src / f"crypto_sort/{prim}/ttsortneon"
        if not sdir.exists():
            sdir = ref_src / f"crypto_sort/{prim}/portable4"
        shdr = sup / f"sort_{prim}_inc"
        shdr.mkdir(exist_ok=True)
        write_text(shdr / "crypto_sort.h",
                   f"#define crypto_sort crypto_sort_{prim}\n"
                   f"void crypto_sort_{prim}(void *, long long);\n")
        for c in sorted(sdir.glob("*.c")):
            comp(c, f"sort_{prim}_{c.stem}.o", [
                "-I", str(sdir), "-I", str(shdr),
                f"-DCRYPTO_NAMESPACE(s)=sc_sort_{prim}_##s",
            ])

    # crypto_stream/chacha20/e/ref + crypto_rng/chacha20/ref + knownrandombytes
    cc_dir = harness_dir / "crypto_stream/chacha20/e/ref"
    cc_inc = sup / "chacha_inc"
    cc_inc.mkdir(exist_ok=True)
    write_text(cc_inc / "crypto_stream.h",
               "#define crypto_stream crypto_stream_chacha20\n"
               "#define crypto_stream_xor crypto_stream_chacha20_xor\n"
               "#define crypto_stream_KEYBYTES 32\n"
               "#define crypto_stream_NONCEBYTES 8\n"
               "int crypto_stream_chacha20(unsigned char *, unsigned long long, const unsigned char *, const unsigned char *);\n"
               "int crypto_stream_chacha20_xor(unsigned char *, const unsigned char *, unsigned long long, const unsigned char *, const unsigned char *);\n")
    comp(cc_dir / "api.c", "chacha_api.o", [
        "-I", str(cc_dir), "-I", str(cc_inc),
        "-DCRYPTO_NAMESPACE(s)=chacha20_ref_##s",
    ])
    comp(cc_dir / "chacha.c", "chacha_core.o", [
        "-I", str(cc_dir), "-I", str(cc_inc),
        "-DCRYPTO_NAMESPACE(s)=chacha20_ref_##s",
    ])

    rng_dir = harness_dir / "crypto_rng/chacha20/ref"
    comp(rng_dir / "rng.c", "rng_chacha20.o", [
        "-I", str(rng_dir),
        "-Dcrypto_rng=crypto_rng",
        "-Dcrypto_rng_KEYBYTES=32",
        "-Dcrypto_rng_OUTPUTBYTES=736",
    ])
    comp(harness_dir / "knownrandombytes/knownrandombytes.c", "knownrandombytes.o")
    comp(krb_c, "kernelrandombytes_stub.o")
    return inc, objs


def analyze_objdump(objdump: str, obj: pathlib.Path) -> dict:
    out = run([objdump, "-d", str(obj)]).stdout
    cur_fn = None
    funcs: dict[str, dict] = {}
    total = {"insns": 0, "loads": 0, "stores": 0, "neon": 0, "q_sp_stores": 0, "q_sp_loads": 0}
    for line in out.splitlines():
        m = SYM_RE.match(line)
        if m:
            cur_fn = m.group(1)
            funcs[cur_fn] = {"insns": 0, "loads": 0, "stores": 0, "neon": 0,
                             "q_sp_stores": 0, "q_sp_loads": 0}
            continue
        if cur_fn is None:
            continue
        im = INSN_RE.match(line)
        if not im:
            continue
        mnem = im.group(1).lower()
        ops = (im.group(2) or "").lower()
        inst_text = f"{mnem} {ops}"
        for d in (funcs[cur_fn], total):
            d["insns"] += 1
            if LOAD_RE.match(mnem):
                d["loads"] += 1
            if STORE_RE.match(mnem):
                d["stores"] += 1
            if NEON_OP_RE.search(ops):
                d["neon"] += 1
            if Q_SPILL_STORE_RE.match(inst_text):
                d["q_sp_stores"] += 1
            if Q_SPILL_LOAD_RE.match(inst_text):
                d["q_sp_loads"] += 1
    return {"total": total, "funcs": funcs}


def compile_impl(cc: str, impl_dir: pathlib.Path, prim: str, impl_tag: str,
                 api_vals: tuple[str, str, str, str], sup_inc: pathlib.Path,
                 out_dir: pathlib.Path, opt: str, strict_warn: bool,
                 emit_asm: bool = False) -> list[pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    hdr_dir = out_dir / "inc"
    hdr_dir.mkdir(exist_ok=True)
    pkb, skb, ctb, ssb = api_vals
    ns = f"crypto_kem_{prim}_{impl_tag}"
    write_text(hdr_dir / "crypto_kem.h", f"""#ifndef CRYPTO_KEM_H
#define CRYPTO_KEM_H
#define crypto_kem_PUBLICKEYBYTES {pkb}
#define crypto_kem_SECRETKEYBYTES {skb}
#define crypto_kem_CIPHERTEXTBYTES {ctb}
#define crypto_kem_BYTES {ssb}
#define crypto_kem_IMPLEMENTATION "{prim}/{impl_tag}"
#define crypto_kem_keypair {ns}_keypair
#define crypto_kem_enc {ns}_enc
#define crypto_kem_dec {ns}_dec
int crypto_kem_keypair(unsigned char *, unsigned char *);
int crypto_kem_enc(unsigned char *, unsigned char *, const unsigned char *);
int crypto_kem_dec(unsigned char *, const unsigned char *, const unsigned char *);
#endif
""")
    cflags = [
        cc, opt, "-march=armv8-a", "-std=c99", "-fno-strict-aliasing",
        f"-DCRYPTO_NAMESPACE(s)={ns}_##s",
        f"-DCRYPTO_SHARED_NAMESPACE(s)={ns}_shared_##s",
        "-I", str(hdr_dir), "-I", str(impl_dir), "-I", str(sup_inc),
    ]
    if strict_warn:
        cflags += ["-Wall", "-Wextra", "-Werror", "-Wno-unused-function"]
    else:
        cflags += ["-Wno-unused-parameter", "-Wno-unused-variable", "-Wno-sign-compare"]

    ver = run([cc, "--version"], check=False)
    is_clang = "clang" in (ver.stdout + ver.stderr).lower() or "clang" in pathlib.Path(cc).name.lower()
    asm_extra = [] if is_clang else ["-fverbose-asm"]
    objs: list[pathlib.Path] = []
    for c in sorted(impl_dir.glob("*.c")):
        o = out_dir / f"{c.stem}.o"
        res = run(cflags + ["-c", str(c), "-o", str(o)], check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Failed compiling {prim}/{impl_tag}/{c.name} ({opt}):\n{res.stderr}")
        if emit_asm:
            sfile = out_dir / f"{c.stem}.s"
            rs = run(cflags + asm_extra + ["-S", str(c), "-o", str(sfile)], check=False)
            if rs.returncode != 0:
                raise RuntimeError(f"Failed emitting asm for {prim}/{impl_tag}/{c.name} ({opt}):\n{rs.stderr}")
        objs.append(o)
    return objs


def count_compiler_q_spills(asm_path: pathlib.Path) -> int:
    pat = re.compile(r"^\s*(?:stp|str|stur|ldp|ldr|ldur)\s+q\d+.*(?:%sfp\b|//.*(?:Spill|Reload))", re.IGNORECASE)
    return sum(1 for ln in asm_path.read_text(encoding="utf-8", errors="ignore").splitlines() if pat.match(ln))


def run_supercop_try(cc: str, qemu: str, harness_dir: pathlib.Path, sup_inc: pathlib.Path,
                     sup_objs: list[pathlib.Path], kem_objs: list[pathlib.Path],
                     kem_hdr_dir: pathlib.Path, out_bin: pathlib.Path,
                     small: bool) -> str:
    mode_flag = ["-DSMALL"] if small else []
    cmd = [
        cc, "-O2", "-march=armv8-a", "-static",
        *mode_flag,
        "-I", str(kem_hdr_dir), "-I", str(sup_inc),
        str(harness_dir / "crypto_kem/try.c"),
        str(harness_dir / "try-anything.c"),
        *[str(o) for o in kem_objs],
        *[str(o) for o in sup_objs],
        "-o", str(out_bin),
    ]
    res = run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Link failed for {out_bin}:\n{res.stderr}")
    r = run([qemu, str(out_bin)], check=False)
    if r.returncode != 0:
        raise RuntimeError(f"QEMU run failed for {out_bin} (rc={r.returncode}):\n{r.stderr}\n{r.stdout}")
    return r.stdout.strip().split()[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--neon-root", required=True, type=pathlib.Path)
    ap.add_argument("--ref-src", required=True, type=pathlib.Path)
    ap.add_argument("--harness-dir", required=True, type=pathlib.Path)
    ap.add_argument("--audit-script", required=True, type=pathlib.Path)
    ap.add_argument("--build-dir", required=True, type=pathlib.Path)
    ap.add_argument("--cc", default="aarch64-linux-gnu-gcc")
    ap.add_argument("--objdump", default="aarch64-linux-gnu-objdump")
    ap.add_argument("--qemu", default="qemu-aarch64-static")
    ap.add_argument("--run-big", action="store_true", help="Also run checksumbig (64 loops)")
    ap.add_argument("--params", nargs="*", default=[p[0] for p in PARAMS])
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    valid_params = {p[0] for p in PARAMS}
    unknown = [p for p in args.params if p not in valid_params]
    if not args.params or unknown:
        print(f"FAIL: invalid --params {args.params!r} (valid: {sorted(valid_params)})", file=sys.stderr)
        return 2
    args.build_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"params": {}}
    all_ok = True

    sup_cache: dict[str, tuple[pathlib.Path, list[pathlib.Path]]] = {}
    for opt in ("-O3", "-Os"):
        sup_cache[opt] = build_support_lib(args.cc, args.ref_src, args.harness_dir, args.build_dir, opt)

    for prim, pkb, skb, ctb, ssb in PARAMS:
        if prim not in args.params:
            continue
        neon_dir = args.neon_root / prim / "neon"
        vec_dir = args.ref_src / "crypto_kem" / prim / "vec"
        want_small = (args.ref_src / "crypto_kem" / prim / "checksumsmall").read_text().strip()
        want_big   = (args.ref_src / "crypto_kem" / prim / "checksumbig").read_text().strip()

        preport: dict = {"checksumsmall_expected": want_small, "checksumbig_expected": want_big, "opts": {}}
        print(f"\n=== {prim} ===", flush=True)

        for opt in ("-O3", "-Os"):
            sup_inc, sup_objs = sup_cache[opt]
            neon_out = args.build_dir / prim / f"neon_{opt.lstrip('-')}"
            vec_out  = args.build_dir / prim / f"vec_{opt.lstrip('-')}"

            neon_objs = compile_impl(args.cc, neon_dir, prim, "neon", (pkb, skb, ctb, ssb),
                                     sup_inc, neon_out, opt, strict_warn=True, emit_asm=True)
            vec_objs  = compile_impl(args.cc, vec_dir, prim, "vec", (pkb, skb, ctb, ssb),
                                     sup_inc, vec_out, opt, strict_warn=False)

            # CT binary audit on every NEON .o using unmodified scripts/audit_ct_binary.py
            env = dict(os.environ, OBJDUMP=args.objdump)
            ct_res = run([sys.executable, str(args.audit_script), *[str(o) for o in neon_objs]],
                         env=env, check=False)
            ct_ok = (ct_res.returncode == 0)
            if not ct_ok:
                all_ok = False
                print(f"FAIL [CT audit {prim} {opt}]:\n{ct_res.stdout}\n{ct_res.stderr}")

            # Static disassembly stats (NEON vs SUPERCOP vec)
            neon_stats = {o.name: analyze_objdump(args.objdump, o) for o in neon_objs}
            vec_stats  = {o.name: analyze_objdump(args.objdump, o) for o in vec_objs}

            def sum_stats(st: dict) -> dict:
                tot = {"insns": 0, "loads": 0, "stores": 0, "neon": 0, "q_sp_stores": 0, "q_sp_loads": 0}
                for v in st.values():
                    for k in tot:
                        tot[k] += v["total"][k]
                return tot

            ntot = sum_stats(neon_stats)
            vtot = sum_stats(vec_stats)

            # Run SUPERCOP checksumsmall under qemu-aarch64-static
            got_small = run_supercop_try(
                args.cc, args.qemu, args.harness_dir, sup_inc, sup_objs,
                neon_objs, neon_out / "inc", neon_out / "try_small", small=True,
            )
            small_ok = (got_small == want_small)
            if not small_ok:
                all_ok = False

            got_big = None
            big_ok = None
            if args.run_big and opt == "-O3":
                got_big = run_supercop_try(
                    args.cc, args.qemu, args.harness_dir, sup_inc, sup_objs,
                    neon_objs, neon_out / "inc", neon_out / "try_big", small=False,
                )
                big_ok = (got_big == want_big)
                if not big_ok:
                    all_ok = False

            print(
                f"  [{opt}] CT={'PASS' if ct_ok else 'FAIL'} | "
                f"checksumsmall={'PASS' if small_ok else 'FAIL'} ({got_small[:16]}...) | "
                + (f"checksumbig={'PASS' if big_ok else 'FAIL'} ({got_big[:16]}...) | " if got_big else "")
                + f"NEON insns={ntot['insns']} (vec_ops={ntot['neon']}, ld={ntot['loads']}, st={ntot['stores']}, q_sp_st={ntot['q_sp_stores']}) "
                f"vs vec/ insns={vtot['insns']} (ld={vtot['loads']}, st={vtot['stores']})",
                flush=True,
            )

            # Enforce 0 compiler Q-register spills across EVERY NEON object (all core + wrapper TUs)
            spill_fail_objs = []
            for o in neon_objs:
                sfile = o.with_suffix(".s")
                if not sfile.is_file():
                    spill_fail_objs.append(f"{o.name}(missing .s)")
                    continue
                n_spills = count_compiler_q_spills(sfile)
                if n_spills > 0:
                    spill_fail_objs.append(f"{o.name}(spills={n_spills})")
            if spill_fail_objs:
                print(f"  [{opt}] FAIL [compiler-q-spills]: {', '.join(spill_fail_objs)}", flush=True)
                all_ok = False

            # Print per-core-object breakdown
            for oname in CORE_OBJ_NAMES:
                if oname in neon_stats:
                    t = neon_stats[oname]["total"]
                    vt = vec_stats.get(oname, {}).get("total", {})
                    v_str = f" (vec/: {vt['insns']} insns, {vt['loads']} ld, {vt['stores']} st)" if vt else ""
                    print(
                        f"    {oname:20s}: {t['insns']:5d} insns | {t['neon']:4d} neon | "
                        f"{t['loads']:4d} ld | {t['stores']:4d} st | q_sp_st={t['q_sp_stores']} q_sp_ld={t['q_sp_loads']}{v_str}",
                        flush=True,
                    )

            preport["opts"][opt] = {
                "ct_ok": ct_ok,
                "checksumsmall_got": got_small,
                "checksumsmall_ok": small_ok,
                "checksumbig_got": got_big,
                "checksumbig_ok": big_ok,
                "neon_total": ntot,
                "vec_total": vtot,
                "neon_objs": {k: v["total"] for k, v in neon_stats.items()},
                "neon_funcs_with_q_sp": {
                    k: {fn: fd for fn, fd in v["funcs"].items() if fd["q_sp_stores"] or fd["q_sp_loads"]}
                    for k, v in neon_stats.items()
                    if any(fd["q_sp_stores"] or fd["q_sp_loads"] for fd in v["funcs"].values())
                },
                "vec_objs": {k: v["total"] for k, v in vec_stats.items()},
            }

        report["params"][prim] = preport

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2))

    print("\nOVERALL:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
