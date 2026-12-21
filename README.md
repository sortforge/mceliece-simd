# mceliece-simd

[![C99 + Rust no_std](https://img.shields.io/badge/C99%20%2B%20Rust-no__std-1f6feb?style=flat)](rust/)
[![SUPERCOP](https://img.shields.io/badge/eBACS-SUPERCOP-1f6feb?style=flat)](crypto_kem/)
[![Lean 4](https://img.shields.io/badge/lean-4-4c566a?style=flat)](proofs/)
[![CI](https://github.com/sortforge/mceliece-simd/actions/workflows/ci.yml/badge.svg)](https://github.com/sortforge/mceliece-simd/actions/workflows/ci.yml)

[C API](include/mceliece_simd.h) | [Rust](rust/) | [SUPERCOP](crypto_kem/) | [Proofs](proofs/) | [Security](SECURITY.md) | [SortForge](https://sortforge.github.io/)

mceliece-simd is a constant-time SIMD implementation of the Classic McEliece post-quantum key encapsulation mechanism. It ships as zero-dependency C99 with no_std Rust bindings and drop-in eBACS/SUPERCOP packages, targeting x86-64 AVX-512 and ARM64 NEON.

## Benchmarks

All numbers are single-process interleaved medians on Intel Xeon against official [eBACS / SUPERCOP 2026](https://bench.cr.yp.to/supercop.html) AVX2 implementations, measured in CPU cycles with an ISA cooldown between blocks.

| Operation | mceliece348864 | mceliece348864f | mceliece6688128 | mceliece6688128f |
| --- | --- | --- | --- | --- |
| keypair | 13.39M vs 29.12M (**2.17x**) | 7.83M vs 19.49M (**2.49x**) | 80.56M vs 237.23M (**2.94x**) | 46.99M vs 141.42M (**3.01x**) |
| pk_gen | 5.13M vs 13.95M (**2.72x**) | 5.25M vs 13.19M (**2.51x**) | 37.05M vs 124.26M (**3.35x**) | 37.98M vs 125.98M (**3.32x**) |
| controlbits | 1.79M vs 3.95M (**2.21x**) | 1.74M vs 4.00M (**2.30x**) | 5.20M vs 10.22M (**1.97x**) | 5.65M vs 15.64M (**2.77x**) |
| apply_benes2x | 564 vs 9,776 (**17.33x**) | 622 vs 9,800 (**15.76x**) | 1,290 vs 9,938 (**7.70x**) | 1,796 vs 15,460 (**8.61x**) |
| enc | 13,956 vs 23,056 (**1.65x**) | 15,430 vs 22,936 (**1.49x**) | 61,644 vs 96,082 (**1.56x**) | 88,624 vs 172,046 (**1.94x**) |

Pairing controlbits with [ttsort](https://github.com/sortforge/ttsort) AVX-512 sorting cuts it further to 1.31M cycles at n=4096 and 3.62M cycles at n=8192. Decapsulation timings and ARM64 silicon cycle counts are omitted until measured on hardware.

## Scope

mceliece-simd is built for deployments that want fast Classic McEliece key generation and routing without sacrificing constant-time execution or adding external dependencies.

- Supports mceliece348864, mceliece348864f, mceliece6688128, and mceliece6688128f.
- Dispatches at runtime on x86-64 AVX-512 and ARM64 NEON, returning an unsupported-CPU error cleanly when hardware lacks the required instructions.
- Takes an explicit RNG callback so callers control entropy in kernels, enclaves, and deterministic tests.
- Includes eight self-contained SUPERCOP directories under [crypto_kem/](crypto_kem/) alongside the standalone C and Rust library.

## Usage

```c
#include "mceliece_simd.h"

if (mceliece_simd_is_supported()) {
    mceliece_simd_348864_keypair(pk, sk, my_csprng, rng_ctx);
    mceliece_simd_348864_enc(ct, ss_enc, pk, my_csprng, rng_ctx);
    mceliece_simd_348864_dec(ss_dec, ct, sk);
    mceliece_simd_zeroize(sk, MCELIECE_SIMD_348864_SECRETKEYBYTES);
}
```

```rust
use mceliece_simd::mceliece348864;

if mceliece_simd::is_supported() {
    let (pk, sk) = mceliece348864::keypair(&mut fill_csprng)?;
    let (ct, ss_enc) = mceliece348864::encapsulate(&pk, &mut fill_csprng)?;
    let ss_dec = mceliece348864::decapsulate(&ct, sk.as_bytes())?;
    assert!(ss_enc.ct_eq(&ss_dec));
}
```

For heap-free no_std Rust builds, disable default features and use keypair_into, encapsulate_into, and decapsulate with caller-owned buffers.

## Verification

mceliece-simd is checked at the algorithm, binary, and runtime levels.

- Core field arithmetic identities and Beneš routing schedules are proved in [Lean 4](proofs/) using standard axioms only.
- All eight AVX-512 and NEON packages match official SUPERCOP 2026 golden checksums and implicit-rejection outputs bit-for-bit.
- Compiled GCC and Clang object files are audited for disallowed instructions, masked memory operations, and vector register stack spills.
- Dynamic secret-dependent branches and memory accesses are tested with Valgrind TIMECOP alongside Clang address and undefined-behavior sanitizers.

mceliece-simd has not undergone an independent third-party audit.
