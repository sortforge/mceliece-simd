/*
 * Vendored ttsort ARM64 NEON constant-time int32 sorter for Classic McEliece controlbits.
 * Strictly isolated inside supercop_kem/ with CRYPTO_NAMESPACE isolation (zero edits to core libttsort.a).
 */
#if !defined(__aarch64__) && !defined(_M_ARM64)
#error "ttsort_neon_i32 requires AArch64 NEON"
#endif

#include "controlbits.h"

#define TTSORT_SUPERCOP_ONLY 1
#define TTSORT_SUPERCOP_INT32_ONLY 1
#define ttsort_optblocker_32     CRYPTO_NAMESPACE(tt_ob32)
#define ttsort_optblocker_64     CRYPTO_NAMESPACE(tt_ob64)
#define ttsort_neon_int32        CRYPTO_NAMESPACE(tt_neon_int32)
#define ttsort_neon_int32_down   CRYPTO_NAMESPACE(tt_neon_int32_down)
#define ttsort_neon_uint32       CRYPTO_NAMESPACE(tt_neon_uint32)
#define ttsort_neon_uint32_down  CRYPTO_NAMESPACE(tt_neon_uint32_down)
#define ttsort_neon_float32      CRYPTO_NAMESPACE(tt_neon_float32)
#define ttsort_neon_float32_down CRYPTO_NAMESPACE(tt_neon_float32_down)
#define ttsort_neon_int64        CRYPTO_NAMESPACE(tt_neon_int64)
#define ttsort_neon_int64_down   CRYPTO_NAMESPACE(tt_neon_int64_down)
#define ttsort_neon_uint64       CRYPTO_NAMESPACE(tt_neon_uint64)
#define ttsort_neon_uint64_down  CRYPTO_NAMESPACE(tt_neon_uint64_down)
#define ttsort_neon_float64      CRYPTO_NAMESPACE(tt_neon_float64)
#define ttsort_neon_float64_down CRYPTO_NAMESPACE(tt_neon_float64_down)

#include "ttsort_neon.inc"

volatile uint32_t ttsort_optblocker_32 = 0;
volatile uint64_t ttsort_optblocker_64 = 0;

void cb_sort_int32(int32_t *x, long long n)
{
    ttsort_neon_int32(x, n);
}
