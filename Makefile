CC          ?= cc
AR          ?= ar
VERSION     := 0.1.0
CFLAGS      ?= -O3 -std=c99 -fno-strict-aliasing -fvisibility=hidden -Wall -Wextra -Werror
SAN_CFLAGS  := -O1 -g -std=c99 -fno-strict-aliasing -fvisibility=hidden -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer

UNAME_M     := $(shell uname -m)
TARGET_ARCH ?= $(UNAME_M)

PARAMS      := 348864 348864f 6688128 6688128f
AVX512_SRCS := benes controlbits decrypt encrypt kem_dec kem_enc kem_keypair pk_gen sk_gen
NEON_BASE   := benes bm controlbits decrypt encrypt fft fft_tr gf kem_dec kem_enc kem_keypair pk_gen sk_gen transpose ttsort_neon_i32 vec128

SHIM_HDRS   := $(wildcard src/shim/*.h)
AVX512_ISA  := -mavx512f -mavx512vl -mavx512dq -mavx512bw -mavx2 -mbmi2 -mpopcnt

CORE_OBJS   := build/mceliece_dispatch.o build/mceliece_shake256.o build/mceliece_sort.o
SAN_CORE    := build/san_mceliece_dispatch.o build/san_mceliece_shake256.o build/san_mceliece_sort.o

ifeq ($(filter x86_64 amd64,$(TARGET_ARCH)),$(TARGET_ARCH))
  DISP_FLAGS := -DMCELIECE_SIMD_ENABLE_AVX512
  KEM_OBJS   := $(foreach p,$(PARAMS),$(foreach s,$(AVX512_SRCS),build/avx512_$(p)_$(s).o))
  SAN_KEM    := $(foreach p,$(PARAMS),$(foreach s,$(AVX512_SRCS),build/san_avx512_$(p)_$(s).o))
else ifeq ($(filter aarch64 arm64,$(TARGET_ARCH)),$(TARGET_ARCH))
  DISP_FLAGS := -DMCELIECE_SIMD_ENABLE_NEON
  KEM_OBJS   := $(foreach p,348864 348864f,$(foreach s,$(NEON_BASE) vec,build/neon_$(p)_$(s).o)) \
                $(foreach p,6688128 6688128f,$(foreach s,$(NEON_BASE),build/neon_$(p)_$(s).o))
  SAN_KEM    := $(foreach p,348864 348864f,$(foreach s,$(NEON_BASE) vec,build/san_neon_$(p)_$(s).o)) \
                $(foreach p,6688128 6688128f,$(foreach s,$(NEON_BASE),build/san_neon_$(p)_$(s).o))
else
  DISP_FLAGS :=
  KEM_OBJS   :=
  SAN_KEM    :=
endif

OBJS     := $(CORE_OBJS) $(KEM_OBJS)
SAN_OBJS := $(SAN_CORE) $(SAN_KEM)

.PHONY: all lib test test-san audit proofs hygiene install clean

all: lib test audit

lib: build/libmceliece_simd.a

build:
	@mkdir -p build

build/mceliece_dispatch.o: src/mceliece_dispatch.c include/mceliece_simd.h | build
	$(CC) $(CFLAGS) $(DISP_FLAGS) -Iinclude -c $< -o $@

build/mceliece_shake256.o: src/mceliece_shake256.c include/mceliece_simd.h | build
	$(CC) $(CFLAGS) -Iinclude -c $< -o $@

build/mceliece_sort.o: src/mceliece_sort.c | build
	$(CC) $(CFLAGS) -Iinclude -c $< -o $@

build/san_mceliece_dispatch.o: src/mceliece_dispatch.c include/mceliece_simd.h | build
	$(CC) $(SAN_CFLAGS) $(DISP_FLAGS) -Iinclude -c $< -o $@

build/san_mceliece_shake256.o: src/mceliece_shake256.c include/mceliece_simd.h | build
	$(CC) $(SAN_CFLAGS) -Iinclude -c $< -o $@

build/san_mceliece_sort.o: src/mceliece_sort.c | build
	$(CC) $(SAN_CFLAGS) -Iinclude -c $< -o $@

define GEN_AVX512_RULE
build/avx512_$(1)_$(2).o: crypto_kem/mceliece$(1)/avx512/$(2).c $$(wildcard crypto_kem/mceliece$(1)/avx512/*.h) $$(SHIM_HDRS) | build
	$$(CC) $$(CFLAGS) $$(AVX512_ISA) -Icrypto_kem/mceliece$(1)/avx512 -Isrc/shim \
		'-DCRYPTO_NAMESPACE(s)=mceliece_simd_$(1)_avx512_##s' -c $$< -o $$@
build/san_avx512_$(1)_$(2).o: crypto_kem/mceliece$(1)/avx512/$(2).c $$(wildcard crypto_kem/mceliece$(1)/avx512/*.h) $$(SHIM_HDRS) | build
	$$(CC) $$(SAN_CFLAGS) $$(AVX512_ISA) -Icrypto_kem/mceliece$(1)/avx512 -Isrc/shim \
		'-DCRYPTO_NAMESPACE(s)=mceliece_simd_$(1)_avx512_##s' -c $$< -o $$@
endef

define GEN_NEON_RULE
build/neon_$(1)_$(2).o: crypto_kem/mceliece$(1)/neon/$(2).c $$(wildcard crypto_kem/mceliece$(1)/neon/*.h crypto_kem/mceliece$(1)/neon/*.inc crypto_kem/mceliece$(1)/neon/*.data) $$(SHIM_HDRS) | build
	$$(CC) $$(CFLAGS) -Wno-unused-function -Icrypto_kem/mceliece$(1)/neon -Isrc/shim \
		'-DCRYPTO_NAMESPACE(s)=mceliece_simd_$(1)_neon_##s' -c $$< -o $$@
build/san_neon_$(1)_$(2).o: crypto_kem/mceliece$(1)/neon/$(2).c $$(wildcard crypto_kem/mceliece$(1)/neon/*.h crypto_kem/mceliece$(1)/neon/*.inc crypto_kem/mceliece$(1)/neon/*.data) $$(SHIM_HDRS) | build
	$$(CC) $$(SAN_CFLAGS) -Wno-unused-function -Icrypto_kem/mceliece$(1)/neon -Isrc/shim \
		'-DCRYPTO_NAMESPACE(s)=mceliece_simd_$(1)_neon_##s' -c $$< -o $$@
endef

$(foreach p,$(PARAMS),$(foreach s,$(AVX512_SRCS),$(eval $(call GEN_AVX512_RULE,$(p),$(s)))))
$(foreach p,348864 348864f,$(foreach s,$(NEON_BASE) vec,$(eval $(call GEN_NEON_RULE,$(p),$(s)))))
$(foreach p,6688128 6688128f,$(foreach s,$(NEON_BASE),$(eval $(call GEN_NEON_RULE,$(p),$(s)))))

build/libmceliece_simd.a: $(OBJS)
	rm -f $@ && $(AR) rcs $@ $(OBJS)

build/test_mceliece_simd: tests/test_mceliece_simd.c build/libmceliece_simd.a
	$(CC) $(CFLAGS) -Iinclude tests/test_mceliece_simd.c build/libmceliece_simd.a -o $@

build/test_mceliece_simd_san: tests/test_mceliece_simd.c $(SAN_OBJS)
	$(CC) $(SAN_CFLAGS) -Iinclude tests/test_mceliece_simd.c $(SAN_OBJS) -o $@

test: build/test_mceliece_simd
	./build/test_mceliece_simd

test-san: build/test_mceliece_simd_san
	./build/test_mceliece_simd_san

audit: $(OBJS)
	python3 scripts/sync_supercop_dirs.py --check
	python3 scripts/audit_ct_binary.py --self-test
	python3 scripts/audit_ct_binary.py build/mceliece_shake256.o build/mceliece_sort.o $(KEM_OBJS)
ifeq ($(filter x86_64 amd64,$(TARGET_ARCH)),$(TARGET_ARCH))
	python3 scripts/audit_mceliece_ct.py
endif

proofs:
	cd proofs && lake build
	python3 scripts/check_lean_axioms.py

hygiene:
	python3 scripts/check_hygiene.py

PREFIX ?= /usr/local
LIBDIR ?= $(PREFIX)/lib
INCDIR ?= $(PREFIX)/include

install: build/libmceliece_simd.a
	install -d "$(DESTDIR)$(LIBDIR)/pkgconfig" "$(DESTDIR)$(INCDIR)"
	install -m 644 build/libmceliece_simd.a "$(DESTDIR)$(LIBDIR)/libmceliece_simd.a"
	install -m 644 include/mceliece_simd.h "$(DESTDIR)$(INCDIR)/mceliece_simd.h"
	sed -e 's|@CMAKE_INSTALL_PREFIX@|$(PREFIX)|g' \
	    -e 's|@MCELIECE_SIMD_PC_LIBDIR@|$(LIBDIR)|g' \
	    -e 's|@MCELIECE_SIMD_PC_INCLUDEDIR@|$(INCDIR)|g' \
	    -e 's|@PROJECT_VERSION@|$(VERSION)|g' \
	    mceliece-simd.pc.in > "$(DESTDIR)$(LIBDIR)/pkgconfig/mceliece-simd.pc"
	chmod 644 "$(DESTDIR)$(LIBDIR)/pkgconfig/mceliece-simd.pc"

clean:
	rm -rf build
