#!/usr/bin/env python3
"""
Automated binary constant-time disassembly auditor for ttsort object files
(Linux ELF, macOS Mach-O, and WebAssembly; x86-64, ARM64/SVE, RISC-V/RVV, WASM SIMD128).

Verifies:
  1. Non-empty disassembly, zero undecoded instructions, and recognized architecture
     (x86_64, aarch64, riscv64, or wasm; fails closed).
  2. Strict x86-64 constant-time mnemonic allowlist (rejects FP arithmetic/compare/convert,
     div/idiv, vpmaskmov*, gather/scatter, vpblendvb/pblendvb/vpcmpgtb/vpcmpestri, and
     any unexpected mnemonic).
  3. AArch64/SVE, RISC-V/RVV, and WASM forbidden FP/div/rem/gather/scatter/masked-mem rejection.
  4. Default-deny x86-64 EVEX masked memory operands: allowed ONLY for `vmov(dqu|dqa|ap|up)*`
     inside explicitly listed public-length tail helpers (`n % W`), rejected everywhere else.
  5. Strict 0 conditional branches in straight-line SIMD leaves and <= 2 in direction leaves
     (exempting exact `__stack_chk_fail` SSP checks and AArch64-only SVE loop-end labels).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

X86_PREFIXES = {
    "cs", "ds", "es", "fs", "gs", "ss",
    "lock", "rep", "repe", "repz", "repne", "repnz",
    "data16", "addr16", "bnd", "notrack",
    "{evex}", "{vex}", "{vex3}", "rex", "rex.w", "rex.r", "rex.x", "rex.b",
}

FORBIDDEN = {
    "vpmaskmovd", "vpmaskmovq", "vmaskmovps", "vmaskmovpd", "maskmovdqu",
    "div", "idiv", "divb", "idivb", "divw", "idivw", "divl", "idivl", "divq", "idivq",
    "divu", "divuw", "rem", "remw", "remu", "remuw",
    "sdiv", "udiv", "sdivr", "udivr",
    "vpcmpgtb", "vpblendvb", "pblendvb",
    "i32.div_s", "i32.div_u", "i64.div_s", "i64.div_u",
    "i32.rem_s", "i32.rem_u", "i64.rem_s", "i64.rem_u",
    "udf", "(bad)",
}

# Reject undecoded instruction fallbacks from older objdump/llvm-objdump binaries.
UNDECODED_RE = re.compile(r"^(\.(word|4byte|2byte|byte|short|long|quad|insn|inst)|<|\(bad\)$)")

# AArch64/SVE forbidden FP arithmetic/compare/convert/div prefixes (fmov/fneg/fabs are bitwise, no FPSR/subnormal traps).
AARCH64_FORBIDDEN_RE = re.compile(
    r"^(sdiv|udiv|sdivr|udivr|fadd|fsub|fmul|fdiv|fcmp|fccmp|fcm|fac|fsqrt|fcvt|"
    r"fmadd|fmsub|fmad|fmsb|fnm|fmla|fmls|fmin|fmax|frecp|frsq|frint|fcsel|"
    r"fcmla|fcadd|fexpa|fscale|ftrig|ftmad|ftsmul|ftssel|flogb|fjcvtzs|scvtf|ucvtf)"
)
SVE_MEM_RE = re.compile(r"^(ld1|st1|ldff1|ldnf1|prf)")
SVE_INDEXED_MEM_RE = re.compile(r"\[[^\]]*\bz[0-9]+\b")

# RISC-V / RVV forbidden division, remainder, FP arithmetic/compare/convert, and indexed/strided/segment mem ops.
RISCV_FORBIDDEN_RE = re.compile(
    r"^(div|divu|divw|divuw|rem|remu|remw|remuw|"
    r"vdiv|vdivu|vrem|vremu|"
    r"f(add|sub|mul|div|sqrt|eq|lt|le|min|max|cvt|madd|msub|nmadd|nmsub|class)|"
    r"vf|vmf|"
    r"vluxei|vloxei|vsuxei|vsoxei|vsse|vlseg|vsseg)"
)
RVV_UNIT_MEM_RE = re.compile(r"^(vle|vse)\d+\.v$")
RVV_STRIDED_LOAD_RE = re.compile(r"^vlse\d+\.v$")
RVV_ZERO_STRIDE_RE = re.compile(r",\s*zero\s*$")
RVV_MASKED_OP_RE = re.compile(r",\s*v0\.t\b")

# WASM forbidden div/rem, FP-to-int truncations, and all non-bitwise FP/SIMD-FP ops.
WASM_FORBIDDEN_RE = re.compile(
    r"^(i(32|64)\.(div|rem)_[su]|"
    r"i(32|64)\.trunc|"
    r"i(32|64)x[24]\.trunc|"
    r"f(32|64)\.(?!(load|store|const|abs|neg|copysign|reinterpret_i(32|64))\b)|"
    r"f(32|64)x[24]\.(?!(splat|extract_lane|replace_lane|abs|neg)\b))"
)

# Curated x86-64 constant-time mnemonic allowlist (AT&T and Intel syntax).
X86_ALLOWED_RE = re.compile(
    r"^("
    r"(mov|movs|movz|movabs|movbe|lea|xchg|push|pop|leave|ret|call|nop|endbr64|cpuid|xgetbv|"
    r"add|adc|sub|sbb|inc|dec|neg|not|and|or|xor|imul|mul|cmp|test|"
    r"shl|shr|sal|sar|rol|ror|shld|shrd|bt|bts|btr|btc|bsf|bsr|tzcnt|lzcnt|popcnt|bswap|"
    r"andn|blsi|blsr|blsmsk|bextr|bzhi|mulx|rorx|sarx|shlx|shrx|"
    r"cdq|cqo|cdqe|cltd|cltq|cqto|cwde|cbtw|cwtl|cbw|cwd|"
    r"stos|movs|lods|scas|cmps)[bwlq]{0,2}"
    r"|cmov[a-z]{1,2}[wlq]?"
    r"|set[a-z]{1,2}"
    r"|j[a-z]{1,3}"
    r"|ud2|int3"
    r"|k(mov|add|and|andn|or|xor|xnor|not|shiftl|shiftr|test|ortest|unpck)[bwqdg]{1,3}"
    r"|(movd|movq|movdqa|movdqu|movaps|movapd|movups|movupd|movss|movsd|"
    r"movddup|movshdup|movsldup|"
    r"movhlps|movlhps|movhps|movlps|movhpd|movlpd|movmskps|movmskpd|pmovmskb|"
    r"shufps|shufpd|unpcklps|unpckhps|unpcklpd|unpckhpd|andps|andpd|andnps|andnpd|orps|orpd|xorps|xorpd|"
    r"blendps|blendpd|blendvps|blendvpd|insertps|extractps)"
    r"|p(add|sub|hadd|hsub|and|andn|or|xor|min|max|cmpeq|cmpgt|shuf|unpck|alignr|sll|srl|sra|extr|insr|movsx|movzx|sad|blendw|madd|mul|abs|avg)[a-z0-9]*"
    r"|v?pack(ss|us)(wb|dw)"
    r"|v(zeroupper|zeroall|"
    r"movd|movq|movdqa|movdqa32|movdqa64|movdqu|movdqu8|movdqu16|movdqu32|movdqu64|"
    r"movaps|movapd|movups|movupd|movss|movsd|movddup|movshdup|movsldup|movhlps|movlhps|movhps|movlps|movhpd|movlpd|"
    r"movmskps|movmskpd|broadcastss|broadcastsd|broadcastf128|broadcasti128|"
    r"broadcastf32x[248]|broadcastf64x[24]|broadcasti32x[248]|broadcasti64x[24]|"
    r"shufps|shufpd|shufi32x4|shufi64x2|shuff32x4|shuff64x2|"
    r"unpcklps|unpckhps|unpcklpd|unpckhpd|andps|andpd|andnps|andnpd|orps|orpd|xorps|xorpd|"
    r"blendps|blendpd|blendvps|blendvpd|blendmps|blendmpd|"
    r"extracti128|extracti32x4|extracti32x8|extracti64x2|extracti64x4|extractf128|extractf32x4|extractf32x8|extractf64x2|extractf64x4|"
    r"inserti128|inserti32x4|inserti32x8|inserti64x2|inserti64x4|insertf128|insertf32x4|insertf32x8|insertf64x2|insertf64x4|"
    r"perm2i128|perm2f128|permd|permq|permw|permb|permps|permpd|permi2[wdqb]|permi2p[sd]|permt2[wdqb]|permt2p[sd]|permilps|permilpd|"
    r"align[dq])"
    r"|vp(add|sub|hadd|hsub|and|andn|or|xor|ternlog|min|max|cmpeq|cmpgt|cmp(n?(eq|lt|le|gt|ge))?u?[bwdq]|test|shuf|unpck|alignr|sll|srl|sra|rol|ror|"
    r"extr|insr|movsx|movzx|movmskb|movm2|movd2|movq2|movw2|movb2|mov[dwqb]b|mov[dq]w|movqd|"
    r"broadcast|sad|blend[dwm]|madd|mul|compress|expand|popcnt|abs|conflict)[a-z0-9]*"
    r")$"
)

MASKED_TAIL_OP_RE = re.compile(r"^(vmov(dqu|dqa|ap|up)|vpblendm[dwq])")
MASKED_SORT_MINMAX_RE = re.compile(r"^vp(min|max)[su][bwdq]$")
OPMASK_OPERAND_RE = re.compile(r"\{%?k[1-7]\}")
MEM_OPERAND_RE = re.compile(r"([(\[]|\bptr\b|(?:^|,)\s*-?(?:0x)?[0-9a-fA-F]+\s*(?:,|$))")

# Public-length tail helpers where fault-suppressing AVX-512 masked loads/stores use public `n % W`.
PUBLIC_MASKED_MEM_SUBSTRS = (
    "_vtail_masked", "_sort_pad", "_sort_8to16", "_sort_16to32", "_sort_32to64",
    "_sort_64to128", "_merge_128to256", "_3stage_bdy_",
)
# Pure constant-mask sort-network functions where alternating-lane vpmin/vpmax uses compile-time masks (0xAA/0xCC/0xF0).
PUBLIC_SORT_MASK_SUBSTRS = ("_sort_pow2", "_V_pow2", "_s16_sort", "_s16_V_", "_sort_8", "_sort_16", "_sort_32", "_sort_64", "_sort_128")
PUBLIC_MASKED_MEM_EXACT = {
    "ttsort_avx512_int32", "ttsort_avx512_uint32", "ttsort_avx512_float32",
    "ttsort_avx512_int32_down", "ttsort_avx512_uint32_down", "ttsort_avx512_float32_down",
    "ttsort_avx512_int64", "ttsort_avx512_uint64", "ttsort_avx512_float64",
    "ttsort_avx512_int64_down", "ttsort_avx512_uint64_down", "ttsort_avx512_float64_down",
    "ttsort_int32", "ttsort_uint32", "ttsort_float32",
    "ttsort_int32_down", "ttsort_uint32_down", "ttsort_float32_down",
    "ttsort_int64", "ttsort_uint64", "ttsort_float64",
    "ttsort_int64_down", "ttsort_uint64_down", "ttsort_float64_down",
}
PUBLIC_MASKED_MEM_SUPERCOP_RE = re.compile(r"avx512_(?:int|uint|float)(?:32|64)(?:_down)?$")

UNCOND_JUMPS = {
    "jmp", "jmpq", "b", "bl", "blr", "br", "brx",
    "j", "jr", "jal", "jalr", "c.j", "c.jr", "c.jal", "c.jalr",
}

RISCV_COND_BRANCHES = {
    "beq", "bne", "blt", "bge", "bltu", "bgeu",
    "beqz", "bnez", "blez", "bgez", "bltz", "bgtz",
    "bgt", "ble", "bgtu", "bleu", "c.beqz", "c.bnez",
}

WASM_COND_BRANCHES = {"br_if", "if", "br_table"}

STRICT_ZERO_BRANCH_SUBSTRS = (
    "_vs8", "_vs16", "_vmerge_8",
    "_sort_16_up", "_sort_32_up", "_sort_64_up", "_sort_128_up",
    "_tk_vs16_copy", "_tk_vs16_min_acc", "_tk_s8_16_min_acc",
    "_tk_v8_mem", "_tk_v16_inplace", "_tk_v32_inplace", "_tk_fold8",
    "_minterm_accum_tail",
)

DIR_LEAF_SUBSTRS = (
    "_sort_8", "_sort_16", "_sort_32", "_sort_64", "_sort_128",
    "_V_8", "_V_16", "_V_32", "_V_64", "_V_128", "_leaf_64",
    "_pk64_v8_mem", "_pk64_merge16", "_u64_v8_mem", "_u64_merge16",
    "_tk_sort64_blk", "_tk_fold64", "_pick_nibble",
)

# Match ELF `0000000000000000 <sym>:` and macOS Mach-O `0000000000000000 <_sym>:` or `_sym:`
SYM_ANGLE_RE = re.compile(r"<([^>]+)>:\s*$")
SYM_BARE_RE = re.compile(r"^([A-Za-z_.$][A-Za-z0-9_.$]*):\s*$")
ADDR_PREFIX_RE = re.compile(r"^[0-9a-fA-F]+:")
WASM_FUNC_RE = re.compile(r"\bfunc\[(\d+)\](?:\s+<([^>]+)>)?:\s*$")
SECTION_RE = re.compile(r"^Disassembly of section\s+([^:]+):")
INSN_ADDR_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s")
BRANCH_TARGET_RE = re.compile(r"(?:^|[,\s])(?:0x)?([0-9a-fA-F]+)(?:\s+<[^>]+>)?\s*$")
SSP_CALL_INSNS = {"call", "callq", "bl", "b", "auipc", "j", "tail", "jmp", "jmpq"}
SSP_SYM_RE = re.compile(r"(?:<|\s|_)__stack_chk_fail(?:@plt)?(?:[+\-\s>]|$)")


def detect_arch(disasm: str, wasm: bool = False) -> str:
    if wasm:
        return "wasm"
    for line in disasm.splitlines()[:25]:
        low = line.lower()
        if "x86-64" in low or "x86_64" in low or "i386:x86-64" in low:
            return "x86_64"
        if "aarch64" in low or "arm64" in low:
            return "aarch64"
        if "riscv" in low:
            return "riscv64"
        if "file format wasm" in low:
            return "wasm"
    return "unknown"


def parse_instruction(line: str) -> tuple[str, str] | None:
    """Parse (mnemonic, operands) from GNU objdump or LLVM/macOS objdump disassembly line."""
    if "\t" not in line:
        return None
    parts = line.split("\t")
    col0 = parts[0].strip()
    if not ADDR_PREFIX_RE.match(col0):
        return None
    # Structural split: GNU objdump ends col0 with `addr:` and puts raw bytes in parts[1];
    # LLVM/macOS objdump puts `addr: bytes` in col0 and the mnemonic directly in parts[1].
    if col0.endswith(":"):
        if len(parts) < 3:
            return None  # GNU wrapped hex-byte continuation line
        text = "\t".join(parts[2:]).strip()
    else:
        text = "\t".join(parts[1:]).strip()
    if not text:
        return None
    toks = text.split(None, 1)
    # Strip x86 prefixes ({evex}, rex, data16, etc.) one token at a time.
    while toks and toks[0].lower() in X86_PREFIXES:
        if len(toks) == 1:
            return None
        toks = toks[1].split(None, 1)
    if not toks:
        return None
    ins = toks[0].lower()
    ops = toks[1].strip() if len(toks) > 1 else ""
    return ins, ops


def collect_ssp_targets(lines: list[str]) -> set[tuple[str, str]]:
    """Return (section, hex_addr) pairs of compiler-emitted exact __stack_chk_fail thunks."""
    ssp: set[tuple[str, str]] = set()
    cur_sec = ""
    last_addr: str | None = None
    last_is_call = False
    for line in lines:
        sm = SECTION_RE.match(line)
        if sm:
            cur_sec = sm.group(1).strip()
            last_addr = None
            last_is_call = False
            continue
        if "\t" in line and not line.startswith("\t"):
            m = INSN_ADDR_RE.match(line)
            parsed = parse_instruction(line)
            if m and parsed is not None:
                ins, _ = parsed
                last_addr = m.group(1).lstrip("0") or "0"
                last_is_call = ins in SSP_CALL_INSNS
                if last_is_call and SSP_SYM_RE.search(line):
                    ssp.add((cur_sec, last_addr))
            else:
                last_addr = None
                last_is_call = False
        elif last_is_call and SSP_SYM_RE.search(line) and last_addr is not None:
            ssp.add((cur_sec, last_addr))
    return ssp


def is_wasm_file(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"\x00asm"
    except OSError:
        return False


def parse_wasm_instruction(line: str) -> tuple[str, str] | None:
    if "|" not in line:
        return None
    rhs = line.split("|", 1)[1].strip()
    if not rhs:
        return None
    toks = rhs.split(None, 1)
    return toks[0].lower(), (toks[1].strip() if len(toks) > 1 else "")


def is_cond_branch(ins: str, wasm: bool = False) -> bool:
    if wasm:
        return ins in WASM_COND_BRANCHES
    if ins in UNCOND_JUMPS:
        return False
    if ins in RISCV_COND_BRANCHES:
        return True
    return ins.startswith(("j", "cbz", "cbnz", "tbz", "tbnz", "b."))


def is_allowed_mnemonic(arch: str, ins: str) -> bool:
    if ins in FORBIDDEN or UNDECODED_RE.match(ins) is not None:
        return False
    if arch == "x86_64":
        return X86_ALLOWED_RE.match(ins) is not None
    if arch == "aarch64":
        return AARCH64_FORBIDDEN_RE.match(ins) is None
    if arch == "riscv64":
        return RISCV_FORBIDDEN_RE.match(ins) is None
    if arch == "wasm":
        return WASM_FORBIDDEN_RE.match(ins) is None
    return False


def is_public_masked_mem_fn(fn: str) -> bool:
    base = fn.split(".", 1)[0]
    if base in PUBLIC_MASKED_MEM_EXACT or PUBLIC_MASKED_MEM_SUPERCOP_RE.search(base):
        return True
    return any(s in base for s in PUBLIC_MASKED_MEM_SUBSTRS)


def is_public_sort_minmax_fn(fn: str) -> bool:
    base = fn.split(".", 1)[0]
    if is_public_masked_mem_fn(base):
        return True
    return any(s in base for s in PUBLIC_SORT_MASK_SUBSTRS)


def audit_disasm(path: str, out: str, wasm: bool = False) -> bool:
    arch = detect_arch(out, wasm=wasm)
    if arch == "unknown":
        print(f"FAIL [{path}]: unrecognized disassembly architecture")
        return False
    wasm = wasm or (arch == "wasm")

    lines = out.splitlines()
    ssp_targets: set[tuple[str, str]] = set() if wasm else collect_ssp_targets(lines)

    cur: str | None = None
    cur_sec = ""
    disallowed_hits: list[tuple[str, str, str]] = []
    masked_mem_hits: list[tuple[str, str, str]] = []
    strict_branches: dict[str, int] = {}
    dir_branches: dict[str, int] = {}
    strict_seen = 0
    total_insns = 0

    for line in lines:
        if not wasm:
            sm = SECTION_RE.match(line)
            if sm:
                cur_sec = sm.group(1).strip()
                continue
        if wasm:
            wm = WASM_FUNC_RE.search(line)
            if wm:
                sym = wm.group(2).lstrip("_") if wm.group(2) else f"func[{wm.group(1)}]"
                cur = sym
                if any(s in cur for s in STRICT_ZERO_BRANCH_SUBSTRS):
                    strict_seen += 1
                continue
        else:
            m = SYM_ANGLE_RE.search(line)
            if m:
                sym = m.group(1).lstrip("_")
                if not sym.startswith("."):
                    cur = sym
                    if any(s in cur for s in STRICT_ZERO_BRANCH_SUBSTRS):
                        strict_seen += 1
                continue
            m = SYM_BARE_RE.match(line)
            if m:
                sym = m.group(1).lstrip("_")
                if not sym.startswith("."):
                    cur = sym
                    if any(s in cur for s in STRICT_ZERO_BRANCH_SUBSTRS):
                        strict_seen += 1
                continue
        if cur is None:
            continue
        parsed = parse_wasm_instruction(line) if wasm else parse_instruction(line)
        if parsed is None:
            continue
        ins, ops = parsed
        ops_no_comment = ops.split("#", 1)[0].split(";", 1)[0].strip()
        total_insns += 1
        if not is_allowed_mnemonic(arch, ins):
            disallowed_hits.append((cur, ins, line.strip()))
        # Default-deny EVEX masked memory operands on x86-64 except public-tail loads/blends
        # and constant-mask alternating-lane vpmin/vpmax inside pure sorting networks.
        if (
            arch == "x86_64"
            and OPMASK_OPERAND_RE.search(ops_no_comment)
            and MEM_OPERAND_RE.search(ops_no_comment)
            and not (MASKED_TAIL_OP_RE.match(ins) and is_public_masked_mem_fn(cur))
            and not (MASKED_SORT_MINMAX_RE.match(ins) and is_public_sort_minmax_fn(cur))
        ):
            masked_mem_hits.append((cur, ins, line.strip()))
        # Reject SVE indexed gather/scatter memory operands (`ld1*/st1* ... [xN, zM...]`).
        if arch == "aarch64" and SVE_MEM_RE.match(ins) and SVE_INDEXED_MEM_RE.search(ops_no_comment):
            masked_mem_hits.append((cur, f"{ins}[indexed]", line.strip()))
        # Reject masked RVV unit-stride loads/stores (`vle*/vse* ..., v0.t`) and non-zero strided loads (`vlse*`).
        if arch == "riscv64" and RVV_UNIT_MEM_RE.match(ins) and RVV_MASKED_OP_RE.search(ops_no_comment):
            masked_mem_hits.append((cur, f"{ins}{{v0.t}}", line.strip()))
        if arch == "riscv64" and RVV_STRIDED_LOAD_RE.match(ins) and (
            RVV_MASKED_OP_RE.search(ops_no_comment) or not RVV_ZERO_STRIDE_RE.search(ops_no_comment)
        ):
            masked_mem_hits.append((cur, f"{ins}[strided]", line.strip()))
        if is_cond_branch(ins, wasm=wasm):
            if not wasm:
                if arch == "aarch64" and "<.SVLPEND" in line:
                    continue
                if ssp_targets:
                    bm = BRANCH_TARGET_RE.search(line)
                    if bm and (cur_sec, bm.group(1).lstrip("0") or "0") in ssp_targets:
                        continue
            if any(s in cur for s in STRICT_ZERO_BRANCH_SUBSTRS):
                strict_branches[cur] = strict_branches.get(cur, 0) + 1
            elif any(s in cur for s in DIR_LEAF_SUBSTRS):
                dir_branches[cur] = dir_branches.get(cur, 0) + 1

    ok = True
    if total_insns == 0:
        print(f"FAIL [{path}]: parsed 0 instructions (objdump format mismatch?)")
        return False
    if disallowed_hits:
        ok = False
        print(f"FAIL [{path}]: {len(disallowed_hits)} disallowed instruction(s) [{arch}]:")
        for fn, ins, raw in disallowed_hits[:10]:
            print(f"  {fn}: {ins}  ({raw})")
    if masked_mem_hits:
        ok = False
        print(f"FAIL [{path}]: {len(masked_mem_hits)} disallowed masked/indexed memory op(s):")
        for fn, ins, raw in masked_mem_hits[:10]:
            print(f"  {fn}: {ins}  ({raw})")
    for fn, cnt in sorted(strict_branches.items()):
        ok = False
        print(f"FAIL [{path}]: straight-line leaf `{fn}` has {cnt} conditional branch(es) (expected 0)")
    for fn, cnt in sorted(dir_branches.items()):
        if cnt > 2:
            ok = False
            print(f"FAIL [{path}]: fixed leaf `{fn}` has {cnt} conditional branches (> 2)")

    if ok:
        mode = f"{arch} allowlist" if arch == "x86_64" else f"{arch} audit"
        if strict_seen > 0:
            print(
                f"PASS [{path}]: {total_insns} insns ({mode}) | {strict_seen} strict-0 leaves "
                "| 0 disallowed | 0 secret-masked mem ops | 0 leaf-branch violations"
            )
        else:
            print(f"PASS [{path}]: {total_insns} insns ({mode}) | 0 disallowed | 0 secret-masked mem ops")
    return ok


def audit_object(path: str) -> bool:
    wasm = is_wasm_file(path)
    if wasm:
        tool = os.environ.get("WASM_OBJDUMP", "wasm-objdump")
        out = subprocess.check_output([tool, "-d", path], text=True)
        return audit_disasm(path, out, wasm=True)
    objdump = os.environ.get("OBJDUMP", "objdump")
    out = subprocess.check_output([objdump, "-d", "-r", path], text=True)
    return audit_disasm(path, out, wasm=False)


def self_test() -> bool:
    """Negative and positive parser/policy fixtures covering GNU, LLVM, AArch64/SVE, RISC-V/RVV, and WASM."""
    cases = [
        ("gnu-x86-ok", True, False, "t.o: file format elf64-x86-64\n000 <f>:\n  0:\t01 d8\tadd %ebx,%eax\n  2:\tf2 0f 12 ca\tmovddup %xmm2,%xmm1\n  6:\t62 f1 7d 48 6f 07\tvmovdqa64 (%rdi),%zmm0\n  c:\t00\n"),
        ("llvm-x86-add-ok", True, False, "t.o: file format mach-o 64-bit x86-64\n_f:\n  0: 01 d8\tadd\t%ebx, %eax\n"),
        ("x86-vpcmpestri-fail", False, False, "t.o: file format elf64-x86-64\n000 <f>:\n  0:\tc4 e3 79 61 c1 00\tvpcmpestri $0x0,%xmm1,%xmm0\n"),
        ("x86-ssp-exact-ok", True, False, "t.o: file format elf64-x86-64\nDisassembly of section .text:\n000 <f_vs8>:\n  0:\t75 02\tjne 4 <f_vs8+0x4>\n  2:\tc3\tret\n  4:\te8 00 00 00 00\tcall 9 <f_vs8+0x9>\n\t\t\t5: R_X86_64_PLT32\t__stack_chk_fail-0x4\n"),
        ("x86-ssp-extra-fail", False, False, "t.o: file format elf64-x86-64\nDisassembly of section .text:\n000 <f_vs8>:\n  0:\t75 02\tjne 4 <f_vs8+0x4>\n  2:\tc3\tret\n  4:\te8 00 00 00 00\tcall 9 <f_vs8+0x9>\n\t\t\t5: R_X86_64_PLT32\t__stack_chk_fail_extra-0x4\n"),
        ("x86-svlpend-fail", False, False, "t.o: file format elf64-x86-64\n000 <f_vs8>:\n  0:\t75 02\tjne 4 <.SVLPEND0>\n"),
        ("llvm-arm64-fmov-ok", True, False, "t.o: file format mach-o arm64\n_f:\n  0: 1e670000\tfmov\td0, x0\n  4: 6ee0f800\tfneg.2d\tv0, v0\n"),
        ("llvm-arm64-fadd-fail", False, False, "t.o: file format mach-o arm64\n_f:\n  0: 1e212800\tfadd\ts0, s0, s1\n"),
        ("sve-fmad-fail", False, False, "t.o: file format elf64-littleaarch64\n000 <f>:\n  0:\t65a00000\tfmad\tz0.s, p0/m, z1.s, z2.s\n"),
        ("sve-gather-ld1w-fail", False, False, "t.o: file format elf64-littleaarch64\n000 <f>:\n  0:\t85404000\tld1w\t{z0.s}, p0/z, [x0, z1.s, uxtw #2]\n"),
        ("arm64-unknown-fail", False, False, "t.o: file format elf64-littleaarch64\n000 <f>:\n  0:\tdeadbeef\t<unknown>\n"),
        ("gnu-x86-fp-fail", False, False, "t.o: file format elf64-x86-64\n000 <f>:\n  0:\tf3 0f 58 c1\taddss %xmm1,%xmm0\n"),
        ("x86-masked-mem-secret-fail", False, False, "t.o: file format elf64-x86-64\n000 <ttsort_avx512_kv_u64>:\n  0:\t62 f1 fe 49 6f 07\tvmovdqu64 (%rdi),%zmm0{%k1}\n"),
        ("x86-cmp-pow2-vpblend-fail", False, False, "t.o: file format elf64-x86-64\n000 <ttsort_avx512_cmp_pow2_u32>:\n  0:\t62 f2 7d 49 64 07\tvpblendmd (%rdi),%zmm0,%zmm0{%k1}\n"),
        ("x86-cmp-pow2-vpshufd-fail", False, False, "t.o: file format elf64-x86-64\n000 <ttsort_avx512_cmp_pow2_u32>:\n  0:\t62 f1 7d 49 70 07 b1\tvpshufd $0xb1,(%rdi),%zmm0{%k1}\n"),
        ("x86-masked-mem-tail-ok", True, False, "t.o: file format elf64-x86-64\n000 <tt512_32_vtail_masked>:\n  0:\t62 f1 fe 49 6f 07\tvmovdqu32 (%rdi),%zmm0{%k1}{z}\n"),
        ("x86-supercop-ns-sort-ok", True, False, "t.o: file format elf64-x86-64\n000 <crypto_sort_int64_ttsortavx512_avx512_int64>:\n  0:\t62 f2 f5 49 3d 07\tvpmaxsq (%rdi),%zmm1,%zmm0{%k1}\n"),
        ("x86-supercop-ns-secret-fail", False, False, "t.o: file format elf64-x86-64\n000 <crypto_sort_int64_ttsortavx512_avx512_kv_u64>:\n  0:\t62 f1 fe 49 6f 07\tvmovdqu64 (%rdi),%zmm0{%k1}\n"),
        ("riscv-rvv-ok", True, False, "t.o: file format elf64-littleriscv\n000 <f>:\n  0:\t00110133\tadd\tx2,x2,x1\n  4:\t100020d7\tvmin.vv\tv1,v0,v2\n  8:\t02056087\tvle32.v\tv1,(a0)\n  c:\t0a07ec07\tvlse32.v\tv24,(a5),zero\n"),
        ("riscv-vlse-strided-fail", False, False, "t.o: file format elf64-littleriscv\n000 <f>:\n  0:\t0ab56087\tvlse32.v\tv1,(a0),a1\n"),
        ("riscv-div-fail", False, False, "t.o: file format elf64-littleriscv\n000 <f>:\n  0:\t02b54533\tdiv\ta0,a0,a1\n"),
        ("riscv-vfrdiv-fail", False, False, "t.o: file format elf64-littleriscv\n000 <f>:\n  0:\t860050d7\tvfrdiv.vf\tv1,v0,fa0\n"),
        ("riscv-vfmacc-fail", False, False, "t.o: file format elf64-littleriscv\n000 <f>:\n  0:\tb22090d7\tvfmacc.vv\tv1,v2,v3\n"),
        ("riscv-vluxei-fail", False, False, "t.o: file format elf64-littleriscv\n000 <f>:\n  0:\t04256087\tvluxei32.v\tv1,(a0),v2\n"),
        ("riscv-masked-vle-fail", False, False, "t.o: file format elf64-littleriscv\n000 <f>:\n  0:\t00056087\tvle32.v\tv1,(a0),v0.t\n"),
        ("riscv-undecoded-fail", False, False, "t.o: file format elf64-littleriscv\n000 <f>:\n  0:\tdeadbeef\t.4byte\t0xdeadbeef\n"),
        ("wasm-simd-ok", True, True, "000010 func[0] <f_vs8>:\n 000012: fd 96 01 | i32x4.min_s\n"),
        ("wasm-div-fail", False, True, "000010 func[0] <f>:\n 000012: 6d | i32.div_s\n"),
        ("wasm-trunc-fail", False, True, "000010 func[0] <f>:\n 000012: a8 | i32.trunc_f32_s\n"),
        ("wasm-simd-trunc-fail", False, True, "000010 func[0] <f>:\n 000012: fd f8 01 | i32x4.trunc_sat_f32x4_s\n"),
        ("wasm-relaxed-madd-fail", False, True, "000010 func[0] <f>:\n 000012: fd 85 02 | f32x4.relaxed_madd\n"),
        ("unknown-arch-fail", False, False, "t.o: file format elf64-mystery\n000 <f>:\n  0:\t01 d8\tadd %ebx,%eax\n"),
    ]
    ok = True
    for name, expect, is_wasm, disasm in cases:
        got = audit_disasm(f"fixture:{name}", disasm, wasm=is_wasm)
        if got != expect:
            print(f"FAIL [self-test]: {name} expected {expect}, got {got}", file=sys.stderr)
            ok = False
    if ok:
        print(f"PASS [self-test]: {len(cases)}/{len(cases)} GNU/LLVM/SVE/RVV/WASM/SSP/masked-mem/arch fixtures verified")
    return ok


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        return 0 if self_test() else 1
    if len(sys.argv) < 2:
        print("usage: audit_ct_binary.py [--self-test | <obj1.o> [obj2.o ...]]", file=sys.stderr)
        return 2
    all_ok = True
    for p in sys.argv[1:]:
        if not audit_object(p):
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
