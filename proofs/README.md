# Formal Proofs

Zero-dependency Lean 4.37.0 proofs for algebraic identities and permutation-routing schedules used in `mceliece-simd`.

## Modules

| Module | What it proves |
|---|---|
| `McElieceAvx512` | GF(2^12) and GF(2^13) multiplication/squaring/inversion identities, bit-slicing invariants, and AVX-512 Beneš lane routing equivalences |
| `BenesRadix4` | Radix-4 fused Beneš permutation schedules and stage-fusion correctness |
| `McElieceNeonBenes` | ARM64 NEON 32-Q-register zero-transpose Beneš intra-register stages (`s = 0..6`) against the reference butterfly network |

## Verification

```sh
(cd proofs && lake build)
python3 scripts/check_lean_axioms.py
```

Every theorem and definition is checked to depend only on Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`), with zero `sorry`, `admit`, or custom axioms.
