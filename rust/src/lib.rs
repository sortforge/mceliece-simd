//! Constant-time SIMD Classic McEliece KEM (AVX-512 and ARM64 NEON).
//!
//! Ships four ISO/IEC 18033-2 / Round-4 parameter sets (`mceliece348864`, `mceliece348864f`,
//! `mceliece6688128`, `mceliece6688128f`) backed by runtime-dispatched x86-64 AVX-512
//! (`avx512f + avx512vl + avx512dq + avx512bw`) and ARM64 NEON C99 kernels.
//!
//! # Security model
//!
//! - Secret keys, error vectors, permutations, and shared secrets never influence branches or
//!   memory access patterns.
//! - [`SharedSecret`] and `alloc`-backed `SecretKey` types redact their `Debug` output and
//!   zeroize their buffers on `Drop`.
//! - On CPUs without a supported SIMD backend (for example, x86-64 without AVX-512), calls
//!   return [`Error::UnsupportedCpu`] cleanly rather than faulting with `SIGILL`.
//! - Disable the default `alloc` feature for heap-free `no_std` builds and use the
//!   `keypair_into` / `encapsulate_into` / `decapsulate` entry points directly.
#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

mod ffi;

#[cfg(test)]
mod tests;

use core::ffi::{c_char, c_int, c_void, CStr};
use core::fmt;
use core::slice;

/// Active SIMD backend detected at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Backend {
    /// x86-64 AVX-512 (`avx512f + avx512vl + avx512dq + avx512bw`).
    Avx512,
    /// ARM64 NEON (`aarch64`).
    Neon,
    /// No supported SIMD backend on the current CPU.
    None,
}

impl Backend {
    /// Returns the lowercase backend identifier (`"avx512"`, `"neon"`, or `"none"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512 => "avx512",
            Self::Neon => "neon",
            Self::None => "none",
        }
    }

    #[must_use]
    pub(crate) fn from_c_name(name: &[u8]) -> Self {
        match name {
            b"avx512" => Self::Avx512,
            b"neon" => Self::Neon,
            _ => Self::None,
        }
    }
}

impl AsRef<str> for Backend {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Errors returned by `mceliece-simd` KEM operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// The current CPU does not support any compiled SIMD backend.
    UnsupportedCpu,
    /// The caller-supplied RNG callback returned an error.
    RngFailed,
    /// An unexpected internal FFI error code was returned.
    Internal,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedCpu => {
                f.write_str("CPU lacks required SIMD backend (AVX-512 or NEON)")
            }
            Self::RngFailed => f.write_str("caller-supplied RNG callback failed"),
            Self::Internal => f.write_str("internal mceliece-simd error"),
        }
    }
}

/// Returns the active runtime-selected SIMD backend.
#[must_use]
pub fn backend() -> Backend {
    // SAFETY: `mceliece_simd_backend_name` returns a static NUL-terminated ASCII literal.
    let ptr: *const c_char = unsafe { ffi::mceliece_simd_backend_name() };
    // SAFETY: `ptr` is non-null and points to a valid static NUL-terminated string.
    let name = unsafe { CStr::from_ptr(ptr) };
    Backend::from_c_name(name.to_bytes())
}

/// Returns `true` if the current CPU supports a compiled SIMD backend.
#[must_use]
pub fn is_supported() -> bool {
    // SAFETY: `mceliece_simd_is_supported` has no preconditions and reads CPU feature flags only.
    unsafe { ffi::mceliece_simd_is_supported() != 0 }
}

/// Securely zeroes `buf` without allowing the compiler to elide the wipe.
pub fn zeroize(buf: &mut [u8]) {
    if buf.is_empty() {
        return;
    }
    // SAFETY: `buf.as_mut_ptr()` is valid for `buf.len()` writable bytes.
    unsafe {
        ffi::mceliece_simd_zeroize(buf.as_mut_ptr().cast::<c_void>(), buf.len());
    }
}

/// A 32-byte Classic McEliece KEM shared secret, zeroized on drop.
pub struct SharedSecret([u8; 32]);

impl SharedSecret {
    /// Returns the shared secret bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Constant-time equality comparison against another [`SharedSecret`].
    #[must_use]
    pub fn ct_eq(&self, other: &Self) -> bool {
        let mut diff = 0u8;
        for (a, b) in self.0.iter().zip(other.0.iter()) {
            diff |= a ^ b;
        }
        diff == 0
    }
}

impl fmt::Debug for SharedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SharedSecret([REDACTED])")
    }
}

impl Drop for SharedSecret {
    fn drop(&mut self) {
        zeroize(&mut self.0);
    }
}

#[inline]
const fn map_rc(rc: c_int) -> Result<(), Error> {
    match rc {
        ffi::OK => Ok(()),
        ffi::ERR_UNSUPPORTED => Err(Error::UnsupportedCpu),
        ffi::ERR_RNG => Err(Error::RngFailed),
        _ => Err(Error::Internal),
    }
}

/// C-ABI trampoline bridging a Rust closure `FnMut(&mut [u8]) -> Result<(), E>`.
///
/// If `rng` panics, unwinding across the `extern "C"` boundary aborts the process.
///
/// # Safety
///
/// `ctx` must point to a valid, uniquely borrowed `F` for the duration of the FFI call,
/// and `out` must be valid for `len` writable bytes when `len > 0`.
unsafe extern "C" fn rng_trampoline<F, E>(out: *mut u8, len: usize, ctx: *mut c_void) -> c_int
where
    F: FnMut(&mut [u8]) -> Result<(), E>,
{
    if ctx.is_null() || (len > 0 && out.is_null()) {
        return -1;
    }
    // SAFETY: Caller passed `&mut rng` cast to `*mut c_void` and holds exclusive access.
    let rng = unsafe { &mut *ctx.cast::<F>() };
    let buf = if len == 0 {
        &mut [][..]
    } else {
        // SAFETY: `out` is non-null and valid for `len` writable bytes from the C kernel;
        // zero-initialize before constructing `&mut [u8]` because C callers pass uninitialized stack buffers.
        unsafe { core::ptr::write_bytes(out, 0, len) };
        // SAFETY: `out` is now initialized and valid for `len` bytes with exclusive access.
        unsafe { slice::from_raw_parts_mut(out, len) }
    };
    if rng(buf).is_ok() {
        0
    } else {
        -1
    }
}

macro_rules! define_param_module {
    (
        $(#[$mod_doc:meta])*
        pub mod $mod_name:ident {
            pk: $pk_bytes:expr,
            sk: $sk_bytes:expr,
            ct: $ct_bytes:expr,
            kp: $ffi_kp:path,
            enc: $ffi_enc:path,
            dec: $ffi_dec:path,
        }
    ) => {
        $(#[$mod_doc])*
        pub mod $mod_name {
            use core::ffi::c_void;
            #[cfg(feature = "alloc")]
            use core::fmt;

            #[cfg(feature = "alloc")]
            use alloc::boxed::Box;
            #[cfg(feature = "alloc")]
            use alloc::vec;

            use crate::{map_rc, rng_trampoline, Error, SharedSecret};
            #[cfg(feature = "alloc")]
            use crate::zeroize;

            /// Public key size in bytes.
            pub const PUBLIC_KEY_BYTES: usize = $pk_bytes;
            /// Secret key size in bytes.
            pub const SECRET_KEY_BYTES: usize = $sk_bytes;
            /// Ciphertext size in bytes.
            pub const CIPHERTEXT_BYTES: usize = $ct_bytes;
            /// Shared secret size in bytes.
            pub const SHARED_SECRET_BYTES: usize = 32;

            /// Generates a keypair directly into caller-provided buffers (`no_alloc`).
            ///
            /// A panicking `rng` callback aborts the process rather than unwinding across FFI.
            ///
            /// # Errors
            ///
            /// Returns [`Error::UnsupportedCpu`] if the CPU lacks AVX-512/NEON, or
            /// [`Error::RngFailed`] if `rng` returns an error (buffers are zeroed on RNG failure).
            pub fn keypair_into<F, E>(
                pk: &mut [u8; PUBLIC_KEY_BYTES],
                sk: &mut [u8; SECRET_KEY_BYTES],
                mut rng: F,
            ) -> Result<(), Error>
            where
                F: FnMut(&mut [u8]) -> Result<(), E>,
            {
                let ctx = core::ptr::addr_of_mut!(rng).cast::<c_void>();
                // SAFETY: `pk` and `sk` have exact parameter-set sizes; `ctx` is valid for the call.
                let rc = unsafe {
                    $ffi_kp(pk.as_mut_ptr(), sk.as_mut_ptr(), rng_trampoline::<F, E>, ctx)
                };
                map_rc(rc)
            }

            /// Encapsulates a fresh shared secret into `ct` against `pk` (`no_alloc`).
            ///
            /// A panicking `rng` callback aborts the process rather than unwinding across FFI.
            ///
            /// # Errors
            ///
            /// Returns [`Error::UnsupportedCpu`] if the CPU lacks AVX-512/NEON, or
            /// [`Error::RngFailed`] if `rng` returns an error (outputs are zeroed on RNG failure).
            pub fn encapsulate_into<F, E>(
                ct: &mut [u8; CIPHERTEXT_BYTES],
                pk: &[u8; PUBLIC_KEY_BYTES],
                mut rng: F,
            ) -> Result<SharedSecret, Error>
            where
                F: FnMut(&mut [u8]) -> Result<(), E>,
            {
                let mut ss = SharedSecret([0u8; SHARED_SECRET_BYTES]);
                let ctx = core::ptr::addr_of_mut!(rng).cast::<c_void>();
                // SAFETY: `ct`, `ss.0`, and `pk` have exact parameter-set sizes; `ctx` is valid.
                let rc = unsafe {
                    $ffi_enc(
                        ct.as_mut_ptr(),
                        ss.0.as_mut_ptr(),
                        pk.as_ptr(),
                        rng_trampoline::<F, E>,
                        ctx,
                    )
                };
                map_rc(rc)?;
                Ok(ss)
            }

            /// Decapsulates `ct` using `sk` in constant time with implicit rejection (`no_alloc`).
            ///
            /// # Errors
            ///
            /// Returns [`Error::UnsupportedCpu`] if the CPU lacks AVX-512/NEON.
            pub fn decapsulate(
                ct: &[u8; CIPHERTEXT_BYTES],
                sk: &[u8; SECRET_KEY_BYTES],
            ) -> Result<SharedSecret, Error> {
                let mut ss = SharedSecret([0u8; SHARED_SECRET_BYTES]);
                // SAFETY: `ss.0`, `ct`, and `sk` have exact parameter-set sizes.
                let rc = unsafe { $ffi_dec(ss.0.as_mut_ptr(), ct.as_ptr(), sk.as_ptr()) };
                map_rc(rc)?;
                Ok(ss)
            }

            /// Heap-backed Classic McEliece public key (requires `alloc` feature).
            #[cfg(feature = "alloc")]
            #[derive(Clone, PartialEq, Eq)]
            pub struct PublicKey(Box<[u8; PUBLIC_KEY_BYTES]>);

            #[cfg(feature = "alloc")]
            impl PublicKey {
                /// Returns the public key bytes.
                #[must_use]
                pub fn as_bytes(&self) -> &[u8; PUBLIC_KEY_BYTES] {
                    &self.0
                }
            }

            #[cfg(feature = "alloc")]
            impl fmt::Debug for PublicKey {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    write!(f, "PublicKey([{} bytes])", PUBLIC_KEY_BYTES)
                }
            }

            /// Heap-backed Classic McEliece secret key, zeroized on drop (requires `alloc` feature).
            #[cfg(feature = "alloc")]
            pub struct SecretKey(Box<[u8; SECRET_KEY_BYTES]>);

            #[cfg(feature = "alloc")]
            impl SecretKey {
                /// Returns the secret key bytes.
                #[must_use]
                pub fn as_bytes(&self) -> &[u8; SECRET_KEY_BYTES] {
                    &self.0
                }
            }

            #[cfg(feature = "alloc")]
            impl fmt::Debug for SecretKey {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("SecretKey([REDACTED])")
                }
            }

            #[cfg(feature = "alloc")]
            impl Drop for SecretKey {
                fn drop(&mut self) {
                    zeroize(&mut self.0[..]);
                }
            }

            /// Generates a heap-backed keypair without placing large keys on the stack.
            ///
            /// A panicking `rng` callback aborts the process rather than unwinding across FFI.
            ///
            /// # Errors
            ///
            /// Returns [`Error::UnsupportedCpu`] or [`Error::RngFailed`].
            #[cfg(feature = "alloc")]
            pub fn keypair<F, E>(rng: F) -> Result<(PublicKey, SecretKey), Error>
            where
                F: FnMut(&mut [u8]) -> Result<(), E>,
            {
                let mut pk = Box::<[u8; PUBLIC_KEY_BYTES]>::try_from(
                    vec![0u8; PUBLIC_KEY_BYTES].into_boxed_slice(),
                )
                .unwrap_or_else(|_| unreachable!());
                let mut sk = Box::<[u8; SECRET_KEY_BYTES]>::try_from(
                    vec![0u8; SECRET_KEY_BYTES].into_boxed_slice(),
                )
                .unwrap_or_else(|_| unreachable!());
                keypair_into(&mut pk, &mut sk, rng)?;
                Ok((PublicKey(pk), SecretKey(sk)))
            }

            /// Encapsulates a shared secret against a [`PublicKey`].
            ///
            /// A panicking `rng` callback aborts the process rather than unwinding across FFI.
            ///
            /// # Errors
            ///
            /// Returns [`Error::UnsupportedCpu`] or [`Error::RngFailed`].
            #[cfg(feature = "alloc")]
            pub fn encapsulate<F, E>(
                pk: &PublicKey,
                rng: F,
            ) -> Result<([u8; CIPHERTEXT_BYTES], SharedSecret), Error>
            where
                F: FnMut(&mut [u8]) -> Result<(), E>,
            {
                let mut ct = [0u8; CIPHERTEXT_BYTES];
                let ss = encapsulate_into(&mut ct, pk.as_bytes(), rng)?;
                Ok((ct, ss))
            }
        }
    };
}

define_param_module! {
    /// Classic McEliece `mceliece348864` (systematic, NIST Level 1).
    pub mod mceliece348864 {
        pk: 261_120,
        sk: 6_492,
        ct: 96,
        kp: crate::ffi::mceliece_simd_348864_keypair,
        enc: crate::ffi::mceliece_simd_348864_enc,
        dec: crate::ffi::mceliece_simd_348864_dec,
    }
}

define_param_module! {
    /// Classic McEliece `mceliece348864f` (semi-systematic, NIST Level 1).
    pub mod mceliece348864f {
        pk: 261_120,
        sk: 6_492,
        ct: 96,
        kp: crate::ffi::mceliece_simd_348864f_keypair,
        enc: crate::ffi::mceliece_simd_348864f_enc,
        dec: crate::ffi::mceliece_simd_348864f_dec,
    }
}

define_param_module! {
    /// Classic McEliece `mceliece6688128` (systematic, NIST Level 5).
    pub mod mceliece6688128 {
        pk: 1_044_992,
        sk: 13_932,
        ct: 208,
        kp: crate::ffi::mceliece_simd_6688128_keypair,
        enc: crate::ffi::mceliece_simd_6688128_enc,
        dec: crate::ffi::mceliece_simd_6688128_dec,
    }
}

define_param_module! {
    /// Classic McEliece `mceliece6688128f` (semi-systematic, NIST Level 5).
    pub mod mceliece6688128f {
        pk: 1_044_992,
        sk: 13_932,
        ct: 208,
        kp: crate::ffi::mceliece_simd_6688128f_keypair,
        enc: crate::ffi::mceliece_simd_6688128f_enc,
        dec: crate::ffi::mceliece_simd_6688128f_dec,
    }
}
