# Formal Proofs

All formal proofs live in standalone Lean 4 with no external dependencies.

## Scope

- Algebraic identities for GF(2^12) and GF(2^13) arithmetic, bit-slicing invariants, and AVX-512 Beneš lane routing.
- Abstract Radix-4 Beneš permutation schedules and stage-fusion equivalences used in controlbits generation.
- ARM64 NEON zero-transpose intra-register Beneš stages against the reference butterfly network.

## Limits

These proofs cover algebraic identities and routing schedules. Compiled binaries are checked separately through SUPERCOP golden checksums, disassembly audits, sanitizers, and Valgrind TIMECOP. See [Security](../SECURITY.md).

## Trust Base

Lean 4 kernel and its three standard axioms: propext, Classical.choice, and Quot.sound, with no sorry, no admit, and no custom axioms.

## Modules

| Root | Proves |
| --- | --- |
| McElieceAvx512 | GF(2^12) and GF(2^13) identities, bit-slicing invariants, and AVX-512 Beneš routing |
| BenesRadix4 | Radix-4 fused Beneš permutation schedules and stage-fusion correctness |
| McElieceNeonBenes | ARM64 NEON intra-register Beneš stages against the reference butterfly |

## Reproducing

```bash
(cd proofs && lake build)
python3 scripts/check_lean_axioms.py
```
