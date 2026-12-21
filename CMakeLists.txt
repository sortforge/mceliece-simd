cmake_minimum_required(VERSION 3.16)
project(mceliece_simd
    VERSION 0.1.0
    DESCRIPTION "Constant-time SIMD Classic McEliece KEM (AVX-512 and ARM64 NEON)"
    HOMEPAGE_URL "https://github.com/sortforge/mceliece-simd"
    LANGUAGES C
)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(MCELIECE_SIMD_IS_TOP_LEVEL ON)
else()
    set(MCELIECE_SIMD_IS_TOP_LEVEL OFF)
endif()
option(MCELIECE_SIMD_BUILD_TESTS "Build mceliece-simd tests" ${MCELIECE_SIMD_IS_TOP_LEVEL})

set(MCELIECE_PARAMS 348864 348864f 6688128 6688128f)
set(MCELIECE_AVX512_SRCS benes controlbits decrypt encrypt kem_dec kem_enc kem_keypair pk_gen sk_gen)
set(MCELIECE_NEON_BASE benes bm controlbits decrypt encrypt fft fft_tr gf kem_dec kem_enc kem_keypair pk_gen sk_gen transpose ttsort_neon_i32 vec128)

add_library(mceliece_simd
    src/mceliece_dispatch.c
    src/mceliece_shake256.c
    src/mceliece_sort.c
)
add_library(mceliece_simd::mceliece_simd ALIAS mceliece_simd)

set_target_properties(mceliece_simd PROPERTIES
    VERSION "${PROJECT_VERSION}"
    SOVERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}"
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

include(GNUInstallDirs)

target_include_directories(mceliece_simd
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(BUILD_SHARED_LIBS)
    target_compile_definitions(mceliece_simd PRIVATE MCELIECE_SIMD_BUILDING PUBLIC MCELIECE_SIMD_SHARED)
endif()

if(NOT MSVC)
    target_compile_options(mceliece_simd PRIVATE
        -fno-strict-aliasing
        -fvisibility=hidden
        -Wall
        -Wextra
        $<$<OR:$<CONFIG:Debug>,$<CONFIG:>>:-O3>
    )
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
    set_source_files_properties(src/mceliece_dispatch.c PROPERTIES
        COMPILE_DEFINITIONS "MCELIECE_SIMD_ENABLE_AVX512"
    )
    foreach(P IN LISTS MCELIECE_PARAMS)
        set(P_DIR "${CMAKE_CURRENT_SOURCE_DIR}/crypto_kem/mceliece${P}/avx512")
        foreach(S IN LISTS MCELIECE_AVX512_SRCS)
            set(SRC "${P_DIR}/${S}.c")
            target_sources(mceliece_simd PRIVATE "${SRC}")
            set_source_files_properties("${SRC}" PROPERTIES
                INCLUDE_DIRECTORIES "${P_DIR};${CMAKE_CURRENT_SOURCE_DIR}/src/shim"
                COMPILE_OPTIONS "-DCRYPTO_NAMESPACE(s)=mceliece_simd_${P}_avx512_##s;-mavx512f;-mavx512vl;-mavx512dq;-mavx512bw;-mavx2;-mbmi2;-mpopcnt"
            )
        endforeach()
    endforeach()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND NOT MSVC)
    set_source_files_properties(src/mceliece_dispatch.c PROPERTIES
        COMPILE_DEFINITIONS "MCELIECE_SIMD_ENABLE_NEON"
    )
    foreach(P IN LISTS MCELIECE_PARAMS)
        set(P_DIR "${CMAKE_CURRENT_SOURCE_DIR}/crypto_kem/mceliece${P}/neon")
        set(P_SRCS ${MCELIECE_NEON_BASE})
        if(P STREQUAL "348864" OR P STREQUAL "348864f")
            list(APPEND P_SRCS vec)
        endif()
        foreach(S IN LISTS P_SRCS)
            set(SRC "${P_DIR}/${S}.c")
            target_sources(mceliece_simd PRIVATE "${SRC}")
            set_source_files_properties("${SRC}" PROPERTIES
                INCLUDE_DIRECTORIES "${P_DIR};${CMAKE_CURRENT_SOURCE_DIR}/src/shim"
                COMPILE_OPTIONS "-DCRYPTO_NAMESPACE(s)=mceliece_simd_${P}_neon_##s;-Wno-unused-function"
            )
        endforeach()
    endforeach()
endif()

if(MCELIECE_SIMD_BUILD_TESTS)
    enable_testing()
    add_executable(test_mceliece_simd tests/test_mceliece_simd.c)
    target_link_libraries(test_mceliece_simd PRIVATE mceliece_simd)
    add_test(NAME test_mceliece_simd COMMAND test_mceliece_simd)
endif()

if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
    set(MCELIECE_SIMD_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
else()
    set(MCELIECE_SIMD_PC_LIBDIR "\${prefix}/${CMAKE_INSTALL_LIBDIR}")
endif()
if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
    set(MCELIECE_SIMD_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
else()
    set(MCELIECE_SIMD_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
endif()
configure_file(mceliece-simd.pc.in "${CMAKE_CURRENT_BINARY_DIR}/mceliece-simd.pc" @ONLY)

install(TARGETS mceliece_simd
    EXPORT mceliece_simdTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
install(FILES include/mceliece_simd.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/mceliece-simd.pc" DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
