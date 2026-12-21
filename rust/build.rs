//! Build script compiling the C99 `mceliece-simd` library via `cc`.

use std::env;
use std::path::{Path, PathBuf};

const PARAMS: &[&str] = &["348864", "348864f", "6688128", "6688128f"];

const AVX512_SRCS: &[&str] = &[
    "benes.c",
    "controlbits.c",
    "decrypt.c",
    "encrypt.c",
    "kem_dec.c",
    "kem_enc.c",
    "kem_keypair.c",
    "pk_gen.c",
    "sk_gen.c",
];

const NEON_BASE_SRCS: &[&str] = &[
    "benes.c",
    "bm.c",
    "controlbits.c",
    "decrypt.c",
    "encrypt.c",
    "fft.c",
    "fft_tr.c",
    "gf.c",
    "kem_dec.c",
    "kem_enc.c",
    "kem_keypair.c",
    "pk_gen.c",
    "sk_gen.c",
    "transpose.c",
    "ttsort_neon_i32.c",
    "vec128.c",
];

fn rerun_dir(dir: &Path) {
    println!("cargo:rerun-if-changed={}", dir.display());
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
        paths.sort();
        for p in paths {
            if p.is_file() {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
    }
}

fn base_build(is_msvc: bool) -> cc::Build {
    let mut b = cc::Build::new();
    // Always compile C kernels at -O3 so branchless constant-time codegen holds in debug builds.
    b.opt_level(3).warnings(true);
    if !is_msvc {
        b.flag("-std=c99")
            .flag("-fno-strict-aliasing")
            .flag("-fvisibility=hidden")
            .define("MCELIECE_SIMD_API", Some(""));
    }
    b
}

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let is_msvc = cc::Build::new().get_compiler().is_like_msvc();

    println!("cargo:rerun-if-changed=rust/build.rs");
    println!("cargo:rerun-if-changed=include/mceliece_simd.h");
    println!("cargo:rerun-if-changed=src/mceliece_dispatch.c");
    println!("cargo:rerun-if-changed=src/mceliece_shake256.c");
    println!("cargo:rerun-if-changed=src/mceliece_sort.c");
    rerun_dir(&root.join("src/shim"));

    let enable_avx512 = arch == "x86_64" && !is_msvc;
    let enable_neon = arch == "aarch64" && !is_msvc;

    let mut core = base_build(is_msvc);
    core.include(root.join("include"))
        .file(root.join("src/mceliece_dispatch.c"))
        .file(root.join("src/mceliece_shake256.c"))
        .file(root.join("src/mceliece_sort.c"));
    if enable_avx512 {
        core.define("MCELIECE_SIMD_ENABLE_AVX512", None);
    } else if enable_neon {
        core.define("MCELIECE_SIMD_ENABLE_NEON", None);
    }
    core.compile("mceliece_simd_core");

    if enable_avx512 {
        for &param in PARAMS {
            let dir = root.join(format!("crypto_kem/mceliece{param}/avx512"));
            rerun_dir(&dir);
            let mut b = base_build(is_msvc);
            b.include(&dir)
                .include(root.join("src/shim"))
                .define(
                    "CRYPTO_NAMESPACE(s)",
                    Some(format!("mceliece_simd_{param}_avx512_##s").as_str()),
                )
                .flag("-mavx512f")
                .flag("-mavx512vl")
                .flag("-mavx512dq")
                .flag("-mavx512bw")
                .flag("-mavx2")
                .flag("-mbmi2")
                .flag("-mpopcnt");
            for &src in AVX512_SRCS {
                b.file(dir.join(src));
            }
            b.compile(&format!("mceliece_simd_{param}_avx512"));
        }
    } else if enable_neon {
        for &param in PARAMS {
            let dir = root.join(format!("crypto_kem/mceliece{param}/neon"));
            rerun_dir(&dir);
            let mut b = base_build(is_msvc);
            b.include(&dir)
                .include(root.join("src/shim"))
                .define(
                    "CRYPTO_NAMESPACE(s)",
                    Some(format!("mceliece_simd_{param}_neon_##s").as_str()),
                )
                .flag("-Wno-unused-function");
            for &src in NEON_BASE_SRCS {
                b.file(dir.join(src));
            }
            if param == "348864" || param == "348864f" {
                b.file(dir.join("vec.c"));
            }
            b.compile(&format!("mceliece_simd_{param}_neon"));
        }
    }
}
