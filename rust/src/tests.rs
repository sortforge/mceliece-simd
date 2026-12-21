extern crate alloc;

use alloc::boxed::Box;
use alloc::format;
use alloc::vec;

use crate::{backend, is_supported, mceliece348864, zeroize, Backend, Error, SharedSecret};

fn det_rng(state: &mut u64) -> impl FnMut(&mut [u8]) -> Result<(), ()> + '_ {
    move |out: &mut [u8]| {
        for b in out.iter_mut() {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *b = (*state >> 56) as u8;
        }
        Ok(())
    }
}

#[test]
fn backend_query_is_consistent() {
    let b = backend();
    assert_eq!(is_supported(), b != Backend::None);
    assert_eq!(format!("{b}"), b.as_str());
    assert_eq!(b.as_ref(), b.as_str());
}

#[test]
fn zeroize_wipes_buffer() {
    let mut buf = [0xA5u8; 64];
    zeroize(&mut buf);
    assert_eq!(buf, [0u8; 64]);
    zeroize(&mut []);
}

#[test]
fn shared_secret_debug_is_redacted_and_ct_eq_works() {
    let a = SharedSecret([0x11u8; 32]);
    let b = SharedSecret([0x11u8; 32]);
    let c = SharedSecret([0x12u8; 32]);
    assert!(a.ct_eq(&b));
    assert!(!a.ct_eq(&c));
    assert_eq!(format!("{a:?}"), "SharedSecret([REDACTED])");
}

#[test]
fn error_display_messages_are_non_empty() {
    assert_ne!(format!("{}", Error::UnsupportedCpu), "");
    assert_ne!(format!("{}", Error::RngFailed), "");
    assert_ne!(format!("{}", Error::Internal), "");
}

#[test]
fn kem_roundtrip_or_unsupported() {
    let mut seed = 0xCAFE_BABE_1234_5678u64;
    let mut pk = Box::<[u8; mceliece348864::PUBLIC_KEY_BYTES]>::try_from(
        vec![0u8; mceliece348864::PUBLIC_KEY_BYTES].into_boxed_slice(),
    )
    .unwrap();
    let mut sk = Box::<[u8; mceliece348864::SECRET_KEY_BYTES]>::try_from(
        vec![0u8; mceliece348864::SECRET_KEY_BYTES].into_boxed_slice(),
    )
    .unwrap();

    let kp_res = mceliece348864::keypair_into(&mut pk, &mut sk, det_rng(&mut seed));
    if !is_supported() {
        assert_eq!(kp_res, Err(Error::UnsupportedCpu));
        let mut ct = [0u8; mceliece348864::CIPHERTEXT_BYTES];
        assert_eq!(
            mceliece348864::encapsulate_into(&mut ct, &pk, det_rng(&mut seed)).unwrap_err(),
            Error::UnsupportedCpu
        );
        assert_eq!(
            mceliece348864::decapsulate(&ct, &sk).unwrap_err(),
            Error::UnsupportedCpu
        );
        return;
    }

    kp_res.expect("keypair_into");
    let mut ct = [0u8; mceliece348864::CIPHERTEXT_BYTES];
    let ss1 = mceliece348864::encapsulate_into(&mut ct, &pk, det_rng(&mut seed)).expect("enc");
    let ss2 = mceliece348864::decapsulate(&ct, &sk).expect("dec");
    assert!(ss1.ct_eq(&ss2));

    ct[0] ^= 0x80;
    let ss_bad = mceliece348864::decapsulate(&ct, &sk).expect("implicit reject");
    assert!(!ss1.ct_eq(&ss_bad));

    let err = mceliece348864::encapsulate_into(&mut ct, &pk, |_: &mut [u8]| Err(())).unwrap_err();
    assert_eq!(err, Error::RngFailed);
    assert_eq!(ct, [0u8; mceliece348864::CIPHERTEXT_BYTES]);
}

#[cfg(feature = "alloc")]
#[test]
fn alloc_api_roundtrip_or_unsupported() {
    let mut seed = 0xDEAD_BEEF_9988_7766u64;
    let res = mceliece348864::keypair(det_rng(&mut seed));
    if !is_supported() {
        assert_eq!(res.unwrap_err(), Error::UnsupportedCpu);
        return;
    }
    let (pk, sk) = res.expect("keypair");
    assert_eq!(format!("{sk:?}"), "SecretKey([REDACTED])");
    let (ct, ss1) = mceliece348864::encapsulate(&pk, det_rng(&mut seed)).expect("encapsulate");
    let ss2 = mceliece348864::decapsulate(&ct, sk.as_bytes()).expect("decapsulate");
    assert!(ss1.ct_eq(&ss2));
}
