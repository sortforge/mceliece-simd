#!/usr/bin/env python3
"""Compile every McEliece AVX-512 TU at -O3 and -Os under GCC and Clang,
audit with unmodified scripts/audit_ct_binary.py, verify symbol namespacing,
and verify ZERO XMM/YMM/ZMM stack spills across EVERY TU and function.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

WORKTREE = pathlib.Path(__file__).resolve().parent.parent
KEM_ROOT = WORKTREE / "crypto_kem"
AUDIT_SCRIPT = WORKTREE / "scripts" / "audit_ct_binary.py"

PARAMS = ["mceliece348864", "mceliece348864f", "mceliece6688128", "mceliece6688128f"]
ISA_FLAGS = ["-mavx512f", "-mavx512vl", "-mavx512dq", "-mavx512bw", "-mavx2", "-mbmi2", "-mpopcnt"]
VEC_REG_RE = re.compile(r"%[xyz]mm\d+")
LABEL_RE = re.compile(r"^([A-Za-z0-9_.]+):")


def detect_compilers(spec: str | None) -> list[str]:
    if spec:
        return [c.strip() for c in spec.split(",") if c.strip()]
    if os.environ.get("CC"):
        return [os.environ["CC"]]
    found: list[str] = []
    if shutil.which("gcc"):
        found.append("gcc")
    for cand in ("clang-18", "clang"):
        if shutil.which(cand):
            found.append(cand)
            break
    return found or ["gcc"]


def is_clang(cc: str) -> bool:
    v = subprocess.run([cc, "--version"], capture_output=True, text=True)
    return "clang" in (v.stdout + v.stderr).lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compilers", default=None, help="Comma-separated compiler list (default: auto-detect gcc + clang)")
    ap.add_argument("--opts", default="-O3,-Os")
    args = ap.parse_args()

    compilers = detect_compilers(args.compilers)
    opts = [o.strip() for o in args.opts.split(",") if o.strip()]
    failures = 0

    with tempfile.TemporaryDirectory(prefix="mc512-audit-") as td_s:
        td = pathlib.Path(td_s)
        inc = td / "inc"
        inc.mkdir()
        (inc / "crypto_kem.h").write_text(
            '#include "api.h"\n'
            "#define CRYPTO_NAMESPACE(s) mc512_ns_##s\n"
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

        total_objs = 0
        for cc in compilers:
            clang_mode = is_clang(cc)
            for opt in opts:
                for param in PARAMS:
                    pdir = KEM_ROOT / param / "avx512"
                    for cf in sorted(pdir.glob("*.c")):
                        tag = f"{pathlib.Path(cc).name}_{opt.lstrip('-')}_{param}_{cf.stem}"
                        obj = td / f"{tag}.o"
                        sfile = td / f"{tag}.s"
                        base_cmd = [
                            cc, opt, "-std=c99",
                            "-Wall", "-Wextra", "-Werror",
                            *ISA_FLAGS, "-I", str(inc), "-I", str(pdir),
                        ]
                        r = subprocess.run([*base_cmd, "-c", str(cf), "-o", str(obj)], capture_output=True, text=True)
                        if r.returncode != 0:
                            print(f"FAIL [compile] {cc} {opt} {param}/{cf.name}:\n{r.stderr}", file=sys.stderr)
                            failures += 1
                            continue
                        total_objs += 1

                        aud = subprocess.run([sys.executable, str(AUDIT_SCRIPT), str(obj)], capture_output=True, text=True)
                        if aud.returncode != 0:
                            print(f"FAIL [ct-audit] {cc} {opt} {param}/{cf.name}:\n{aud.stdout}{aud.stderr}", file=sys.stderr)
                            failures += 1

                        nm = subprocess.run(["nm", "--defined-only", "-g", str(obj)], capture_output=True, text=True)
                        if nm.returncode != 0:
                            print(f"FAIL [nm] {cc} {opt} {param}/{cf.name} (rc={nm.returncode}):\n{nm.stderr}", file=sys.stderr)
                            failures += 1
                            continue
                        for line in nm.stdout.splitlines():
                            parts = line.split()
                            if len(parts) >= 3:
                                sym = parts[2]
                                if not sym.startswith("mc512_ns_") and sym not in {
                                    "crypto_kem_keypair", "crypto_kem_enc", "crypto_kem_dec"
                                }:
                                    print(f"FAIL [sym] {cc} {param}/{cf.name}: un-namespaced global {sym}", file=sys.stderr)
                                    failures += 1

                        # Strict zero vector-spill check across EVERY TU and function (-O3 and -Os)
                        extra_s = [] if clang_mode else ["-fverbose-asm"]
                        rs = subprocess.run([*base_cmd, *extra_s, "-S", str(cf), "-o", str(sfile)], capture_output=True, text=True)
                        if rs.returncode != 0:
                            print(f"FAIL [asm] {cc} {opt} {param}/{cf.name}:\n{rs.stderr}", file=sys.stderr)
                            failures += 1
                            continue
                        spills: dict[str, int] = {}
                        cur_fn = ""
                        for line in sfile.read_text().splitlines():
                            m = LABEL_RE.match(line)
                            if m and not m.group(1).startswith(".L"):
                                cur_fn = m.group(1)
                            if clang_mode:
                                if ("Spill" in line or "Reload" in line) and VEC_REG_RE.search(line):
                                    spills[cur_fn] = spills.get(cur_fn, 0) + 1
                            else:
                                if "%sfp" in line and VEC_REG_RE.search(line):
                                    spills[cur_fn] = spills.get(cur_fn, 0) + 1
                        if spills:
                            print(f"FAIL [vec-spill] {cc} {opt} {param}/{cf.name}: {spills}", file=sys.stderr)
                            failures += 1

        if failures == 0:
            print(
                f"PASS [mceliece-ct-audit]: {total_objs} objects across {','.join(compilers)} "
                f"({','.join(opts)}) x 4 params | 0 CT violations | 0 vector spills | 0 symbol leaks"
            )
            return 0
        print(f"FAIL [mceliece-ct-audit]: {failures} failure(s)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
