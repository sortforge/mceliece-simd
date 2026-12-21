# Security Policy

## Threat Model

mceliece-simd runs Classic McEliece key generation, encapsulation, and decapsulation without branching on secrets or indexing memory by secrets.

- Secret: secret keys, Goppa polynomials, support permutations, Beneš control bits, error vectors, syndromes, and shared secrets. Failed RNG calls zero all output buffers before returning, and Rust SecretKey and SharedSecret types wipe their memory on drop.
- Public: parameter set choice, public keys, ciphertexts, and runtime CPU feature flags. Rejection-sampling termination flags are explicitly marked at SUPERCOP reference crypto_declassify sites.

## Verification

Every CI run checks the library at the algorithm, binary, and runtime levels.

- Disassembly audits check compiled library objects and standalone SUPERCOP packages across GCC and Clang for disallowed instructions, masked memory operations, vector stack spills, and symbol isolation.
- Valgrind TIMECOP taint tracking verifies keypair, encapsulation, valid decapsulation, and tampered-ciphertext implicit rejection across all four AVX-512 parameter sets.
- Clang AddressSanitizer, UndefinedBehaviorSanitizer, and SUPERCOP golden checksums cover all four parameter sets.
- Standalone Lean 4 proofs in [Proofs](proofs/README.md) cover field identities and Beneš routing schedules with standard axioms only.

mceliece-simd has not undergone an independent third-party audit.

## Build Notes

- Build with -O3 or -Os and -fno-strict-aliasing. The repository build files set these flags by default.
- Always supply a cryptographically secure random number generator to keypair and encapsulation entry points.

## Reporting a Vulnerability

Report suspected timing leaks, cryptographic bugs, or memory-safety issues privately through GitHub Security Advisories on sortforge/mceliece-simd.
