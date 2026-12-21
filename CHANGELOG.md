# Changelog

All notable changes to `mceliece-simd` are documented in this file.

## [0.1.0] - 2026-12-21

### Added
- Standalone C99 library (`libmceliece_simd.a`) with clean public header `include/mceliece_simd.h`, `Makefile`, `CMakeLists.txt`, and `pkg-config` file.
- Zero-dependency `no_std` Rust crate (`mceliece-simd`) with optional `alloc` key wrappers, `Drop` zeroization, redacted `Debug`, and strict `clippy::pedantic` lints.
- Four Classic McEliece Round-4 parameter sets (`mceliece348864`, `mceliece348864f`, `mceliece6688128`, `mceliece6688128f`) with runtime-dispatched x86-64 AVX-512 and ARM64 NEON backends.
- Eight self-contained drop-in eBACS/SUPERCOP packages under `crypto_kem/`.
- Lean 4.37.0 formal proofs (`McElieceAvx512`, `BenesRadix4`, `McElieceNeonBenes`) with zero-axiom-leak checking.
- Constant-time disassembly, vector-spill, Valgrind TIMECOP, and SUPERCOP golden-checksum verification scripts.
