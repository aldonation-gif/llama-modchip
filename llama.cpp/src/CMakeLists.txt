llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-modchip-loop.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    llama-vocab-regex.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

# Modchip SealKV: propagate active ggml-cpu SIMD ISA flags to SealKV custom-op translation units
# while strictly preserving Zero-ZMM hygiene on non-AVX512 builds (e.g. -DGGML_AVX2=ON -DGGML_AVX512=OFF).
set(LLAMA_SEALKV_SIMD_FLAGS "")
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i.86|x86)$")
    if (MSVC)
        if (GGML_AVX512)
            list(APPEND LLAMA_SEALKV_SIMD_FLAGS /arch:AVX512)
        elseif (GGML_AVX2)
            list(APPEND LLAMA_SEALKV_SIMD_FLAGS /arch:AVX2)
        elseif (GGML_AVX)
            list(APPEND LLAMA_SEALKV_SIMD_FLAGS /arch:AVX)
        endif()
    else()
        if (GGML_NATIVE)
            list(APPEND LLAMA_SEALKV_SIMD_FLAGS -march=native)
        else()
            if (GGML_F16C)
                list(APPEND LLAMA_SEALKV_SIMD_FLAGS -mf16c)
            endif()
            if (GGML_FMA)
                list(APPEND LLAMA_SEALKV_SIMD_FLAGS -mfma)
            endif()
            if (GGML_AVX)
                list(APPEND LLAMA_SEALKV_SIMD_FLAGS -mavx)
            endif()
            if (GGML_AVX2)
                list(APPEND LLAMA_SEALKV_SIMD_FLAGS -mavx2)
            endif()
            if (GGML_AVX512)
                list(APPEND LLAMA_SEALKV_SIMD_FLAGS -mavx512f -mavx512cd -mavx512vl -mavx512dq -mavx512bw)
            endif()
        endif()
    endif()
endif()
if (LLAMA_SEALKV_SIMD_FLAGS)
    set_source_files_properties(llama-graph.cpp llama-kv-cache.cpp
        PROPERTIES COMPILE_OPTIONS "${LLAMA_SEALKV_SIMD_FLAGS}")
endif()

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
