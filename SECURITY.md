# Security Policy

## Threat Model

mceliece-simd implements Classic McEliece key generation, encapsulation, and decapsulation without branching on secrets or indexing memory by secrets.

- **Secret:** secret keys, Goppa polynomials, support permutations, Beneš control bits, error vectors, syndromes, and shared secrets. Public-API buffers are zeroized on RNG callback failure, and Rust `SecretKey` and `SharedSecret` wrappers wipe their memory on `Drop`.
- **Public:** parameter set selection, public keys, ciphertexts, and runtime CPU feature flags. Rejection-sampling loop termination bits are explicitly marked at SUPERCOP reference `crypto_declassify` sites.

## Verification

- **Disassembly & spill audits:** `make audit` runs `audit_ct_binary.py` on compiled library objects (`mceliece_shake256.o`, `mceliece_sort.o`, and backend KEM objects) to check for disallowed variable-time instructions and masked memory operands, and runs `audit_mceliece_ct.py` on all 192 standalone SUPERCOP AVX-512 objects across GCC and Clang (`-O3` and `-Os`) to verify zero disallowed instructions, zero EVEX masked memory operands, zero vector stack spills, and strict symbol namespacing.
- **Dynamic taint tracking:** `scripts/verify_timecop.py` runs Valgrind TIMECOP across keypair, encapsulation, valid decapsulation, and tampered-ciphertext implicit rejection, alongside a negative control confirming missing `crypto_declassify` annotations are caught.
- **Sanitizers & KAT parity:** Clang AddressSanitizer + UndefinedBehaviorSanitizer and bit-exact SUPERCOP `checksumsmall` / `checksumbig` checks cover all four parameter sets.
- **Formal proofs:** Lean 4 proofs in [proofs/](proofs/README.md) cover GF arithmetic identities and Beneš routing schedules with zero `sorry`, `admit`, or custom axioms.

mceliece-simd has not undergone an independent third-party audit.

## Build Notes

- Build with `-O3` or `-Os` and `-fno-strict-aliasing`. The repository `Makefile`, `CMakeLists.txt`, and `rust/build.rs` enforce these flags automatically.
- Always supply a cryptographically secure random number generator to `mceliece_simd_*_keypair` and `mceliece_simd_*_enc`.

## Reporting a Vulnerability

Report suspected timing leaks, cryptographic bugs, or memory-safety issues privately through GitHub Security Advisories on `sortforge/mceliece-simd`.
