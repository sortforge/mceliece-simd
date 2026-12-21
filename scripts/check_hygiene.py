#!/usr/bin/env python3
"""Fast structural hygiene, version parity, ABI export, sync, and Lean checks for mceliece-simd."""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LEAN_MAX_LINES = 350


def check_versions(errors: list[str]) -> None:
    h = (ROOT / "include/mceliece_simd.h").read_text()
    maj = re.search(r"#define\s+MCELIECE_SIMD_VERSION_MAJOR\s+(\d+)", h)
    mn = re.search(r"#define\s+MCELIECE_SIMD_VERSION_MINOR\s+(\d+)", h)
    pat = re.search(r"#define\s+MCELIECE_SIMD_VERSION_PATCH\s+(\d+)", h)
    if not (maj and mn and pat):
        errors.append("include/mceliece_simd.h: missing MCELIECE_SIMD_VERSION_{MAJOR,MINOR,PATCH}")
        return
    h_ver = f"{maj.group(1)}.{mn.group(1)}.{pat.group(1)}"

    hb = re.search(r"\(v([0-9.]+)\)", h.splitlines()[1] if len(h.splitlines()) > 1 else "")
    mk = re.search(r"^VERSION\s*:=\s*([0-9.]+)", (ROOT / "Makefile").read_text(), re.M)
    cm = re.search(r"project\(mceliece_simd\s+VERSION\s+([0-9.]+)", (ROOT / "CMakeLists.txt").read_text())
    cg = re.search(r'^version\s*=\s*"([0-9.]+)"', (ROOT / "Cargo.toml").read_text(), re.M)
    cf = re.search(r"^version:\s*([0-9.]+)", (ROOT / "CITATION.cff").read_text(), re.M)
    lk = re.search(r'^version\s*=\s*"([0-9.]+)"', (ROOT / "proofs/lakefile.toml").read_text(), re.M)
    for name, m in [
        ("include/mceliece_simd.h banner", hb),
        ("Makefile", mk),
        ("CMakeLists.txt", cm),
        ("Cargo.toml", cg),
        ("CITATION.cff", cf),
        ("proofs/lakefile.toml", lk),
    ]:
        if not m or m.group(1) != h_ver:
            got = m.group(1) if m else "<missing>"
            errors.append(f"{name}: version {got!r} != include/mceliece_simd.h {h_ver!r}")


def parse_header_exports(errors: list[str]) -> set[str]:
    h = (ROOT / "include/mceliece_simd.h").read_text()
    no_comments = re.sub(r"/\*.*?\*/", "", h, flags=re.S)
    exports: set[str] = set()
    for m in re.finditer(r"([^\n;{}]*\b(mceliece_simd_[a-z0-9_]+)\s*\([^;{}]*\))\s*;", no_comments):
        decl, name = m.group(1).strip(), m.group(2)
        if "MCELIECE_SIMD_API" not in decl:
            errors.append(f"include/mceliece_simd.h: public declaration {name!r} missing MCELIECE_SIMD_API")
        exports.add(name)
    if not exports:
        errors.append("include/mceliece_simd.h: found 0 MCELIECE_SIMD_API declarations")
    return exports


def check_shared_exports(so_path: pathlib.Path, expected: set[str], errors: list[str]) -> None:
    r = subprocess.run(["nm", "-D", "--defined-only", str(so_path)], capture_output=True, text=True)
    if r.returncode != 0:
        errors.append(f"nm failed on {so_path}: {r.stderr.strip()}")
        return
    exported: set[str] = set()
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in {"T", "D", "R", "B"}:
            sym = parts[2].split("@")[0]
            if sym.startswith("_") or sym in {"__bss_start", "_edata", "_end"}:
                continue
            exported.add(sym)
    extra = exported - expected
    missing = expected - exported
    if extra:
        errors.append(f"{so_path}: unexpected exported symbols: {sorted(extra)}")
    if missing:
        errors.append(f"{so_path}: missing exported symbols: {sorted(missing)}")


def check_lean_files(errors: list[str]) -> None:
    for p in sorted((ROOT / "proofs").rglob("*.lean")):
        if ".lake" in p.parts:
            continue
        lines = p.read_text().splitlines()
        if len(lines) > LEAN_MAX_LINES:
            errors.append(f"{p.relative_to(ROOT)}: {len(lines)} lines > {LEAN_MAX_LINES} limit")
        text = "\n".join(lines)
        for bad in (r"\bsorry\b", r"\badmit\b", r"^\s*axiom\b"):
            if re.search(bad, text, re.M):
                errors.append(f"{p.relative_to(ROOT)}: forbidden Lean construct {bad}")


def check_supercop_metadata(errors: list[str]) -> None:
    params = ("mceliece348864", "mceliece348864f", "mceliece6688128", "mceliece6688128f")
    required = ("api.h", "architectures", "implementors", "goal-constbranch", "goal-constindex", "README")
    for p in params:
        for impl in ("avx512", "neon"):
            d = ROOT / "crypto_kem" / p / impl
            if not d.is_dir():
                errors.append(f"missing SUPERCOP directory: {d.relative_to(ROOT)}")
                continue
            for f in required:
                if not (d / f).is_file():
                    errors.append(f"missing SUPERCOP metadata: {(d / f).relative_to(ROOT)}")
            for cf in d.glob("*.[ch]"):
                if re.search(r'#\s*include\s*"\.\./', cf.read_text()):
                    errors.append(f"{cf.relative_to(ROOT)}: forbidden parent-relative #include")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-so", type=pathlib.Path, default=None, help="Verify .dynsym exports of libmceliece_simd.so")
    args = ap.parse_args()

    errors: list[str] = []
    check_versions(errors)
    expected = parse_header_exports(errors)
    check_lean_files(errors)
    check_supercop_metadata(errors)

    sync = subprocess.run([sys.executable, str(ROOT / "scripts/sync_supercop_dirs.py"), "--check"],
                          capture_output=True, text=True)
    if sync.returncode != 0:
        errors.append(f"sync_supercop_dirs.py --check failed: {sync.stdout}{sync.stderr}".strip())

    if args.check_so is not None:
        check_shared_exports(args.check_so, expected, errors)

    if errors:
        for e in errors:
            print(f"FAIL [hygiene]: {e}", file=sys.stderr)
        return 1
    print(f"PASS [hygiene]: versions synced | {len(expected)} public API symbols | 8 SUPERCOP dirs | Lean clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
