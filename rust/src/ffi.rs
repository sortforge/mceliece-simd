//! Raw C FFI bindings matching `include/mceliece_simd.h`.

use core::ffi::{c_char, c_int, c_void};

pub(crate) const OK: c_int = 0;
pub(crate) const ERR_UNSUPPORTED: c_int = -1;
pub(crate) const ERR_RNG: c_int = -3;

pub(crate) type RngFn = unsafe extern "C" fn(out: *mut u8, len: usize, ctx: *mut c_void) -> c_int;

extern "C" {
    pub(crate) fn mceliece_simd_backend_name() -> *const c_char;
    pub(crate) fn mceliece_simd_is_supported() -> c_int;
    pub(crate) fn mceliece_simd_zeroize(buf: *mut c_void, len: usize);

    pub(crate) fn mceliece_simd_348864_keypair(
        pk: *mut u8,
        sk: *mut u8,
        rng: RngFn,
        rng_ctx: *mut c_void,
    ) -> c_int;
    pub(crate) fn mceliece_simd_348864_enc(
        ct: *mut u8,
        ss: *mut u8,
        pk: *const u8,
        rng: RngFn,
        rng_ctx: *mut c_void,
    ) -> c_int;
    pub(crate) fn mceliece_simd_348864_dec(ss: *mut u8, ct: *const u8, sk: *const u8) -> c_int;

    pub(crate) fn mceliece_simd_348864f_keypair(
        pk: *mut u8,
        sk: *mut u8,
        rng: RngFn,
        rng_ctx: *mut c_void,
    ) -> c_int;
    pub(crate) fn mceliece_simd_348864f_enc(
        ct: *mut u8,
        ss: *mut u8,
        pk: *const u8,
        rng: RngFn,
        rng_ctx: *mut c_void,
    ) -> c_int;
    pub(crate) fn mceliece_simd_348864f_dec(ss: *mut u8, ct: *const u8, sk: *const u8) -> c_int;

    pub(crate) fn mceliece_simd_6688128_keypair(
        pk: *mut u8,
        sk: *mut u8,
        rng: RngFn,
        rng_ctx: *mut c_void,
    ) -> c_int;
    pub(crate) fn mceliece_simd_6688128_enc(
        ct: *mut u8,
        ss: *mut u8,
        pk: *const u8,
        rng: RngFn,
        rng_ctx: *mut c_void,
    ) -> c_int;
    pub(crate) fn mceliece_simd_6688128_dec(ss: *mut u8, ct: *const u8, sk: *const u8) -> c_int;

    pub(crate) fn mceliece_simd_6688128f_keypair(
        pk: *mut u8,
        sk: *mut u8,
        rng: RngFn,
        rng_ctx: *mut c_void,
    ) -> c_int;
    pub(crate) fn mceliece_simd_6688128f_enc(
        ct: *mut u8,
        ss: *mut u8,
        pk: *const u8,
        rng: RngFn,
        rng_ctx: *mut c_void,
    ) -> c_int;
    pub(crate) fn mceliece_simd_6688128f_dec(ss: *mut u8, ct: *const u8, sk: *const u8) -> c_int;
}
