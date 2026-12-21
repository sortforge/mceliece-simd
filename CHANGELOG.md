# Changelog

All notable changes to mceliece-simd are documented in this file.

## 0.1.0 - 2026-12-21

### Added
- Standalone zero-dependency C99 library with runtime AVX-512 and ARM64 NEON dispatch, Makefile, CMake, and pkg-config support.
- Zero-dependency no_std Rust crate with optional alloc key wrappers, drop zeroization, and strict pedantic lints.
- Four Classic McEliece parameter sets: mceliece348864, mceliece348864f, mceliece6688128, and mceliece6688128f.
- Eight self-contained drop-in eBACS/SUPERCOP packages under crypto_kem.
- Standalone Lean 4 proofs for field identities and Beneš routing schedules.
- Disassembly, vector-spill, Valgrind TIMECOP, and SUPERCOP golden-checksum verification scripts.
