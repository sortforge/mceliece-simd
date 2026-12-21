# mceliece-simd

[![C99 + Rust no_std](https://img.shields.io/badge/C99%20%2B%20Rust-no__std-1f6feb?style=flat)](rust/)
[![SUPERCOP](https://img.shields.io/badge/eBACS-SUPERCOP-1f6feb?style=flat)](crypto_kem/)
[![Lean 4](https://img.shields.io/badge/lean-4-4c566a?style=flat)](proofs/)
[![CI](https://github.com/sortforge/mceliece-simd/actions/workflows/ci.yml/badge.svg)](https://github.com/sortforge/mceliece-simd/actions/workflows/ci.yml)

[C API](include/mceliece_simd.h) | [Rust](rust/) | [SUPERCOP](crypto_kem/) | [Proofs](proofs/) | [Security](SECURITY.md) | [SortForge](https://sortforge.github.io/)

mceliece-simd is a constant-time SIMD implementation of the Classic McEliece post-quantum KEM for x86-64 AVX-512 and ARM64 NEON. It ships as a zero-dependency C99 library, a `no_std` Rust crate, and eight self-contained drop-in eBACS/SUPERCOP packages with Lean 4 formal proofs.

## Benchmarks

Single-process interleaved medians on Intel Xeon (`avx512f + avx512vl + avx512dq + avx512bw`, `gcc 13.3.0 -O3`) against official `supercop-20261216/crypto_kem/mceliece*/avx`, using balanced ABBA blocks separated by `vzeroupper` and a 5 ms ISA turbo cooldown ([bench_mceliece.py](scripts/bench_mceliece.py)):

| Operation | `mceliece348864` | `mceliece348864f` | `mceliece6688128` | `mceliece6688128f` |
|---|---|---|---|---|
| `keypair` | 13.39M vs 29.12M (**2.17x**) | 7.83M vs 19.49M (**2.49x**) | 80.56M vs 237.23M (**2.94x**) | 46.99M vs 141.42M (**3.01x**) |
| `pk_gen` | 5.13M vs 13.95M (**2.72x**) | 5.25M vs 13.19M (**2.51x**) | 37.05M vs 124.26M (**3.35x**) | 37.98M vs 125.98M (**3.32x**) |
| `controlbits` | 1.79M vs 3.95M (**2.21x**) | 1.74M vs 4.00M (**2.30x**) | 5.20M vs 10.22M (**1.97x**) | 5.65M vs 15.64M (**2.77x**) |
| `apply_benes2x` | 564 vs 9,776 (**17.33x**) | 622 vs 9,800 (**15.76x**) | 1,290 vs 9,938 (**7.70x**) | 1,796 vs 15,460 (**8.61x**) |
| `enc` | 13,956 vs 23,056 (**1.65x**) | 15,430 vs 22,936 (**1.49x**) | 61,644 vs 96,082 (**1.56x**) | 88,624 vs 172,046 (**1.94x**) |

Values are CPU cycles (mceliece-simd AVX-512 vs SUPERCOP AVX2), apples-to-apples using identical SUPERCOP `2026avx2` `crypto_sort`. Pairing AVX-512 `controlbits` with [ttsort](https://github.com/sortforge/ttsort) AVX-512 `crypto_sort` brings `controlbits` down to 1.31M cycles (`n = 4096`) and 3.62M cycles (`n = 8192`). Decapsulation timings and ARM64 silicon cycle counts are omitted until re-measured on hardware after a benchmark-script fix.

## Scope

- Implements four ISO/IEC 18033-2 / Round-4 parameter sets: `mceliece348864`, `mceliece348864f`, `mceliece6688128`, and `mceliece6688128f`.
- Dispatches at runtime on x86-64 (`avx512f + avx512vl + avx512dq + avx512bw`) and ARM64 (`neon`). On CPUs without a compiled SIMD backend, API calls return `MCELIECE_SIMD_ERR_UNSUPPORTED` / `Error::UnsupportedCpu` rather than faulting.
- Takes an explicit caller-supplied RNG callback for deterministic KAT testing and `no_std` / kernel / enclave integration.
- Ships self-contained drop-in SUPERCOP directories under [`crypto_kem/`](crypto_kem/) alongside the standalone C99 and Rust library.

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

For `no_std` builds without an allocator, disable default features (`default-features = false`) and call `keypair_into`, `encapsulate_into`, and `decapsulate` with caller-owned buffers.

## Verification

- **SUPERCOP golden checksums:** All 8 packages (`4 x avx512` and `4 x neon`) match official `supercop-20261216` `checksumsmall` (`-O3`, `-Os`) and `checksumbig` (`-O3`) bit-for-bit, plus unaligned-pointer KAT and tampered-ciphertext implicit-rejection parity.
- **Constant-time and spill audits:** `scripts/audit_mceliece_ct.py` audits 192/192 standalone SUPERCOP AVX-512 objects across GCC and Clang (`-O3`, `-Os`) against the x86-64 constant-time ISA allowlist (zero variable-time instructions, zero EVEX masked memory operations), zero vector stack spills, and zero un-namespaced symbol leaks; `make audit` also runs `audit_ct_binary.py` on the standalone library's compiled `mceliece_shake256.o`, `mceliece_sort.o`, and AVX-512 objects. ARM64 NEON passes the AArch64 constant-time instruction denylist and indexed/masked-memory checks under GCC and Clang and 0 Q-register spills across 156/156 Clang objects.
- **Valgrind TIMECOP:** `scripts/verify_timecop.py` checks dynamic secret-dependent branches and secret-dependent memory accesses across all 4 AVX-512 parameter sets with 0 errors (via SIMDe lowering for Valgrind 3.22 EVEX compatibility) and a verified positive negative-control (`rc=99`).
- **Formal proofs:** Algebraic identities and Beneš permutation schedules are verified in [Lean 4](proofs/) using only Lean's three standard axioms.

mceliece-simd has not undergone an independent third-party audit.
