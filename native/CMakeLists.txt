cmake_minimum_required(VERSION 3.28)

if(UNIX AND NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
  find_program(TELA_CXX NAMES g++-15 g++-14 g++-13 g++)
  if(TELA_CXX)
    set(CMAKE_CXX_COMPILER ${TELA_CXX})
    set(CMAKE_CUDA_HOST_COMPILER ${TELA_CXX})
    if(NOT DEFINED CMAKE_C_COMPILER AND NOT DEFINED ENV{CC})
      string(REGEX REPLACE "(^|/)g\\+\\+(-[0-9]+)?$" "\\1gcc\\2" _tela_c_guess "${TELA_CXX}")
      if(NOT _tela_c_guess STREQUAL "${TELA_CXX}" AND EXISTS "${_tela_c_guess}")
        set(CMAKE_C_COMPILER "${_tela_c_guess}")
      endif()
    endif()
  endif()
endif()
if(UNIX AND NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND EXISTS /usr/local/cuda/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 89 120)
endif()

project(tela LANGUAGES C CXX CUDA)

option(TELA_TESTS "Build the tests" ON)
option(TELA_ROOFLINE_BENCH "Build GPU roofline benchmark CLI" ON)
option(TELA_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on tela targets" OFF)
set(TELA_SANITIZER "" CACHE STRING "Optional host sanitizer mode: empty, asan, or tsan")
set_property(CACHE TELA_SANITIZER PROPERTY STRINGS "" asan tsan)

if(TELA_SANITIZER AND NOT MSVC)
  # Applied after project() so CUDA compiler ABI detection (CUDAHOSTCXX) never inherits host sanitizer runtimes.
  if(TELA_SANITIZER STREQUAL "asan")
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:C>:-fsanitize=address,undefined;-fno-omit-frame-pointer;-fno-sanitize-recover=all;-fsanitize=float-divide-by-zero>"
      "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer;-D_GLIBCXX_ASSERTIONS;-fno-sanitize-recover=all;-fsanitize=float-divide-by-zero>"
    )
    add_link_options("$<$<LINK_LANGUAGE:C,CXX>:-fsanitize=address,undefined>")
  elseif(TELA_SANITIZER STREQUAL "tsan")
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:C>:-fsanitize=thread;-fno-omit-frame-pointer>"
      "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=thread;-fno-omit-frame-pointer;-D_GLIBCXX_ASSERTIONS>"
    )
    add_link_options("$<$<LINK_LANGUAGE:C,CXX>:-fsanitize=thread>")
  else()
    message(FATAL_ERROR "Unsupported TELA_SANITIZER='${TELA_SANITIZER}' (expected '', 'asan', or 'tsan')")
  endif()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/Zc:preprocessor;/Zc:__cplusplus;/bigobj>")
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

find_package(CUDAToolkit REQUIRED)

find_package(Threads REQUIRED)

add_library(tela_httplib INTERFACE)
target_include_directories(tela_httplib SYSTEM INTERFACE ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
target_link_libraries(tela_httplib INTERFACE Threads::Threads)
if(WIN32)
  target_link_libraries(tela_httplib INTERFACE ws2_32 crypt32)
endif()
add_library(httplib::httplib ALIAS tela_httplib)

set(TELA_HAS_SM120A_ENABLED OFF)
set(_tela_120a_archs)
set(_tela_archs)
foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(NOT _arch MATCHES "^(native|all|all-major)$")
    list(APPEND _tela_archs ${_arch})
    continue()
  endif()
  foreach(_cc 120 121)
    try_compile(_compiled SOURCE_FROM_CONTENT sm_${_cc}.cu
                "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == ${_cc}0\n#error tela: sm_${_cc} is built\n#endif\nint main() { return 0; }\n"
                NO_CACHE LOG_DESCRIPTION "Does ${_arch} build sm_${_cc}?"
                CMAKE_FLAGS -DCMAKE_CUDA_ARCHITECTURES=${_arch} OUTPUT_VARIABLE _diagnostic)
    if(_diagnostic MATCHES "tela: sm_${_cc} is built")
      list(APPEND _tela_archs ${_cc})
    endif()
  endforeach()
endforeach()
foreach(_arch IN LISTS _tela_archs)
  if(_arch MATCHES "^(12[01])(a|f)?$")
    list(APPEND _tela_120a_archs ${CMAKE_MATCH_1})
  endif()
endforeach()
list(REMOVE_DUPLICATES _tela_120a_archs)
if(_tela_120a_archs AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
  set(TELA_HAS_SM120A_ENABLED ON)
endif()
set(_tela_cuda_archs_list ${CMAKE_CUDA_ARCHITECTURES})
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native" AND _tela_archs)
  set(_tela_cuda_archs_list ${_tela_archs})
endif()
list(JOIN _tela_cuda_archs_list "," _tela_cuda_archs_str)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/tela_cuda_archs.h"
     CONTENT "#pragma once\n#define TELA_CUDA_ARCHITECTURES_STR \"@_tela_cuda_archs_str@\"\n"
     @ONLY)

function(tela_apply_warnings target)
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "INTERFACE_LIBRARY")
    return()
  endif()
  if(MSVC)
    set(_msvc_flags /W4 /utf-8 /Zc:preprocessor /Zc:__cplusplus /bigobj /wd4100 /wd4244 /wd4267 /wd4324 /wd4456 /wd4457 /wd4458 /wd4459 /we4715)
    if(TELA_WARNINGS_AS_ERRORS)
      list(APPEND _msvc_flags /WX)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_msvc_flags}>")
    if(target STREQUAL "tela_kernels" OR target STREQUAL "tela_kernels_120a")
      # Both targets compile third-party CUTLASS 3.x / CuTe headers, which fail MSVC /permissive- on CUDA 13.4.
      target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor,/Zc:__cplusplus,/bigobj,/permissive>")
    else()
      target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor,/Zc:__cplusplus,/bigobj>")
    endif()
  else()
    set(_has_sanitizer OFF)
    if(TELA_SANITIZER OR CMAKE_CXX_FLAGS MATCHES "-fsanitize=" OR CMAKE_CXX_FLAGS_RELWITHDEBINFO MATCHES "-fsanitize=")
      set(_has_sanitizer ON)
    endif()
    set(_cxx_flags -Wall -Wextra -Wno-missing-field-initializers -Werror=switch -Werror=return-type -Wformat -Wformat-security -Woverloaded-virtual)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      list(APPEND _cxx_flags -Wno-dangling-reference)
      if(_has_sanitizer)
        # GCC sanitizer instrumentation triggers false-positive -Wmaybe-uninitialized inside libstdc++ <regex>.
        list(APPEND _cxx_flags -Wno-maybe-uninitialized)
      endif()
    endif()
    if(TELA_WARNINGS_AS_ERRORS)
      list(APPEND _cxx_flags -Werror)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_cxx_flags}>")
    if(NOT _has_sanitizer)
      if(target MATCHES "^test_")
        set(_frame_limit 65536)
      else()
        set(_frame_limit 32768)
      endif()
      target_compile_options(${target} PRIVATE
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-Wframe-larger-than=${_frame_limit}>"
      )
    endif()
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror=return-type,-Werror=switch>"
    )
  endif()
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--Werror=cross-execution-space-call>"
    "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RelWithDebInfo>>:-lineinfo>"
    "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:--ptxas-options=--warn-on-local-memory-usage>"
  )
endfunction()

function(tela_library name)
  file(GLOB_RECURSE _sources CONFIGURE_DEPENDS ${ARGN})
  add_library(${name} STATIC ${_sources})
  tela_apply_warnings(${name})
endfunction()

set(_tela_os_sources
  src/core/os/mem.cpp
  src/core/os/proc.cpp
  src/core/os/term.cpp
  src/core/os/fs.cpp
)

add_library(tela_core STATIC
  src/core/arena.cpp
  src/core/check.cpp
  src/core/fetch.cpp
  src/core/heap.cpp
  src/core/log.cpp
  ${_tela_os_sources}
  src/core/perf.cpp
  src/core/pinned_uploader.cpp
  src/core/ring.cpp
  src/core/safetensors.cpp
  src/core/spill_file.cpp
)
tela_apply_warnings(tela_core)
target_include_directories(tela_core PUBLIC src include)
target_include_directories(tela_core SYSTEM PRIVATE third_party)
target_link_libraries(tela_core PUBLIC CUDA::cudart)
if(UNIX AND NOT APPLE)
  target_link_libraries(tela_core PRIVATE ${CMAKE_DL_LIBS})
elseif(WIN32)
  target_link_libraries(tela_core PRIVATE shell32)
endif()

file(GLOB_RECURSE _tela_kernel_sources CONFIGURE_DEPENDS src/kernels/*.cpp src/kernels/*.cu)
list(FILTER _tela_kernel_sources EXCLUDE REGEX "(^|/)w4a4_c\\.cu$")
set(_tela_kernel_120a_sources ${_tela_kernel_sources})
list(FILTER _tela_kernel_sources EXCLUDE REGEX "_120a\\.cu$")
list(FILTER _tela_kernel_120a_sources INCLUDE REGEX "_120a\\.cu$")
add_library(tela_kernels STATIC ${_tela_kernel_sources})
target_link_libraries(tela_kernels PUBLIC tela_core CUDA::cublasLt)
target_include_directories(tela_kernels PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_include_directories(tela_kernels SYSTEM PRIVATE third_party/cutlass/include)
tela_apply_warnings(tela_kernels)
if(_tela_kernel_120a_sources AND TELA_HAS_SM120A_ENABLED)
  add_library(tela_kernels_120a OBJECT ${_tela_kernel_120a_sources})
  target_include_directories(tela_kernels_120a PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
  target_include_directories(tela_kernels_120a SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/cutlass/include)
  set_target_properties(tela_kernels_120a PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9" AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.31")
    set_target_properties(tela_kernels_120a PROPERTIES CUDA_ARCHITECTURES "120f-real")
  elseif(CMAKE_VERSION VERSION_LESS "3.31")
    set_target_properties(tela_kernels_120a PROPERTIES CUDA_ARCHITECTURES OFF)
    foreach(_a IN LISTS _tela_120a_archs)
      target_compile_options(tela_kernels_120a PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${_a}a,code=sm_${_a}a>"
      )
    endforeach()
  else()
    set(_tela_120_real_archs)
    foreach(_a IN LISTS _tela_120a_archs)
      list(APPEND _tela_120_real_archs "${_a}a-real")
    endforeach()
    set_target_properties(tela_kernels_120a PROPERTIES CUDA_ARCHITECTURES "${_tela_120_real_archs}")
  endif()
  target_link_libraries(tela_kernels_120a PRIVATE tela_core)
  tela_apply_warnings(tela_kernels_120a)
  target_compile_definitions(tela_kernels PRIVATE TELA_HAVE_SM120_ARCH=1)
  target_sources(tela_kernels PRIVATE $<TARGET_OBJECTS:tela_kernels_120a>)
endif()

file(GLOB tela_spark_sources CONFIGURE_DEPENDS src/kernels/attn/spark/*.cu)
list(FILTER tela_spark_sources EXCLUDE REGEX "reblock(_project)?\\.cu$")
set_source_files_properties(${tela_spark_sources} PROPERTIES COMPILE_OPTIONS --use_fast_math)

tela_library(tela_gpu src/gpu/*.cpp)
target_link_libraries(tela_gpu PUBLIC tela_kernels)

tela_library(tela_plan src/plan/*.cpp src/plan/*.cu)
target_link_libraries(tela_plan PUBLIC tela_kernels)

tela_library(tela_lora src/lora/*.cpp src/lora/*.cu)
target_link_libraries(tela_lora PUBLIC tela_kernels)
target_include_directories(tela_lora SYSTEM PRIVATE third_party)

add_library(tela_nn STATIC
  src/nn/norm.cpp
  src/nn/linear.cpp
  src/nn/mlp.cpp
)
target_link_libraries(tela_nn PUBLIC tela_kernels tela_lora)
tela_apply_warnings(tela_nn)

add_library(tela_vram STATIC
  src/models/common/vram.cpp
)
target_include_directories(tela_vram PUBLIC src)
target_link_libraries(tela_vram PUBLIC tela_core CUDA::cudart)
tela_apply_warnings(tela_vram)

add_library(tela_common STATIC
  src/models/common/blob_store.cpp
  src/models/common/dial.cpp
  src/models/common/graph.cpp
  src/models/common/horizon_basis.cu
  src/models/common/plato_key.cpp
  src/models/common/sampler.cu
  src/models/common/guidance.cu
  src/models/common/spectral.cpp
  src/models/common/spectral_kernels.cu
  src/models/common/quantize.cpp
  src/models/common/hessian.cu
  src/models/common/tokenizer.cpp
  src/models/common/tokenizer_load.cpp
  src/models/common/fit.cpp
  src/models/common/tile.cpp
  src/models/common/resample.cpp
)
target_link_libraries(tela_common PUBLIC tela_vram tela_nn tela_gpu tela_plan)
target_include_directories(tela_common SYSTEM PRIVATE third_party)
target_compile_definitions(tela_common PRIVATE TELA_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
tela_apply_warnings(tela_common)

add_library(tela_engine_util STATIC
  src/engine/options.cpp
  src/engine/banner.cpp
  src/engine/media.cpp
  src/engine/inpaint.cpp
)
target_link_libraries(tela_engine_util PUBLIC tela_common)
target_include_directories(tela_engine_util SYSTEM PRIVATE third_party)
target_compile_definitions(tela_engine_util PRIVATE TELA_STATIC TELA_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
tela_apply_warnings(tela_engine_util)

add_library(tela_h3_dit STATIC
  src/models/h3/adaln_prune.cpp
  src/models/h3/asym.cpp
  src/models/h3/controlnet.cpp
  src/models/h3/layout.cpp
  src/models/h3/lora_policy.cpp
  src/models/h3/ref_lora.cpp
  src/models/h3/step_head.cpp
  src/models/h3/dit.cpp
  src/models/h3/dit_branch.cpp
  src/models/h3/dit_graph.cpp
  src/models/h3/dit_quantize.cpp
  src/models/h3/dit_weights.cpp
  src/models/h3/dit_sampler.cpp
  src/models/h3/dit_spectral.cpp
  src/models/h3/dit_windowed.cpp
  src/models/h3/dwd_head.cpp
  src/models/h3/refmod.cpp
  src/models/h3/kernels/dit_embed.cu
  src/models/h3/kernels/dwd_kernels.cu
)
target_link_libraries(tela_h3_dit PUBLIC tela_common)
target_include_directories(tela_h3_dit SYSTEM PRIVATE third_party)
tela_apply_warnings(tela_h3_dit)

add_library(tela_h3_video_vae STATIC
  src/models/h3/video_vae.cpp
  src/models/h3/video_vae_encode.cpp
  src/models/h3/image_vae.cpp
  src/models/h3/tae.cpp
  src/models/h3/kernels/video_vae_attn.cu
  src/models/h3/kernels/video_vae_patch.cu
  src/models/h3/kernels/video_vae_quant.cu
  src/models/h3/kernels/video_vae_w4a4.cu
  src/models/h3/kernels/image_vae_kernels.cu
  src/models/h3/kernels/tae.cu
)
target_link_libraries(tela_h3_video_vae PUBLIC tela_common)
tela_apply_warnings(tela_h3_video_vae)

add_library(tela_h3_audio_vae STATIC
  src/models/h3/audio_vae.cpp
  src/models/h3/audio_vae_weights.cpp
  src/models/h3/kernels/audio_vae_kernels.cu
)
target_link_libraries(tela_h3_audio_vae PUBLIC tela_common)
tela_apply_warnings(tela_h3_audio_vae)

add_library(tela_h3_latent_upscaler STATIC
  src/models/h3/latent_upscaler.cpp
  src/models/h3/kernels/latent_upscaler_kernels.cu
)
target_link_libraries(tela_h3_latent_upscaler PUBLIC tela_common)
tela_apply_warnings(tela_h3_latent_upscaler)

add_library(tela_qwen3vl STATIC
  src/models/qwen3vl/qwen3vl.cpp
  src/models/qwen3vl/qwen3vl_weights.cpp
  src/models/qwen3vl/qwen3vl_tokens.cpp
  src/models/qwen3vl/kernels/qwen3vl_kernels.cu
)
target_link_libraries(tela_qwen3vl PUBLIC tela_common)
target_include_directories(tela_qwen3vl SYSTEM PRIVATE third_party)
tela_apply_warnings(tela_qwen3vl)

add_library(tela_wan_vae STATIC
  src/models/wan_vae/wan_vae_weights.cpp
  src/models/wan_vae/wan_vae_encode.cpp
  src/models/wan_vae/lightvae_decode.cpp
  src/models/wan_vae/kernels/ops.cu
)
target_link_libraries(tela_wan_vae PUBLIC tela_common)
tela_apply_warnings(tela_wan_vae)

add_library(tela_seedvr2 STATIC
  src/models/seedvr2/options.cpp
  src/models/seedvr2/window.cpp
  src/models/seedvr2/dit_weights.cpp
  src/models/seedvr2/dit.cpp
  src/models/seedvr2/vae.cpp
  src/models/seedvr2/vae_weights.cpp
  src/models/seedvr2/pipeline.cpp
  src/models/seedvr2/kernels/ops.cu
  src/models/seedvr2/kernels/vae_ops.cu
  src/models/seedvr2/kernels/color_fix.cu
)
target_link_libraries(tela_seedvr2 PUBLIC tela_engine_util)
target_include_directories(tela_seedvr2 SYSTEM PRIVATE third_party)
target_compile_definitions(tela_seedvr2 PRIVATE TELA_STATIC)
tela_apply_warnings(tela_seedvr2)

add_library(tela_relayvsr STATIC
  src/models/relayvsr/options.cpp
  src/models/relayvsr/schedule.cpp
  src/models/relayvsr/dit_weights.cpp
  src/models/relayvsr/dit.cpp
  src/models/relayvsr/flash_vae.cpp
  src/models/relayvsr/pipeline.cpp
  src/models/relayvsr/kernels/ops.cu
)
target_link_libraries(tela_relayvsr PUBLIC tela_engine_util)
target_include_directories(tela_relayvsr SYSTEM PRIVATE third_party)
target_compile_definitions(tela_relayvsr PRIVATE TELA_STATIC)
tela_apply_warnings(tela_relayvsr)

add_library(tela_ideogram4 STATIC
  src/models/ideogram4/options.cpp
  src/models/ideogram4/lora_policy.cpp
  src/models/ideogram4/snapback.cpp
  src/models/ideogram4/vae.cpp
  src/models/ideogram4/dit_weights.cpp
  src/models/ideogram4/dit.cpp
  src/models/ideogram4/pipeline.cpp
  src/models/ideogram4/kernels/ops.cu
  src/models/ideogram4/kernels/attn_d256.cu
)
target_link_libraries(tela_ideogram4 PUBLIC tela_qwen3vl tela_engine_util)
target_include_directories(tela_ideogram4 SYSTEM PRIVATE third_party)
target_compile_definitions(tela_ideogram4 PRIVATE TELA_STATIC TELA_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
tela_apply_warnings(tela_ideogram4)

set(TELA_CODEC_GAZER_ROOT "" CACHE PATH "Prefix of patched FFmpeg 5.1 (codec_gazer) libs")
set(_tela_cg_ext "")
foreach(_cg_cand "${TELA_CODEC_GAZER_ROOT}" "$ENV{TELA_CODEC_GAZER_ROOT}" "$ENV{H3_CODEC_GAZER_ROOT}" "$ENV{H3_DATA}/tools/codec_gazer")
  if(_cg_cand AND EXISTS "${_cg_cand}/lib/libavformat${CMAKE_SHARED_LIBRARY_SUFFIX}" AND EXISTS "${_cg_cand}/lib/libavcodec${CMAKE_SHARED_LIBRARY_SUFFIX}" AND EXISTS "${_cg_cand}/lib/libavutil${CMAKE_SHARED_LIBRARY_SUFFIX}")
    set(_tela_cg_dir "${_cg_cand}")
    set(_tela_cg_ext "${CMAKE_SHARED_LIBRARY_SUFFIX}")
    break()
  elseif(_cg_cand AND EXISTS "${_cg_cand}/lib/libavformat.a" AND EXISTS "${_cg_cand}/lib/libavcodec.a" AND EXISTS "${_cg_cand}/lib/libavutil.a")
    set(_tela_cg_dir "${_cg_cand}")
    set(_tela_cg_ext ".a")
    break()
  endif()
endforeach()

add_library(tela_h3_pipeline STATIC
  src/models/h3/options.cpp
  src/models/h3/geometry.cpp
  src/models/h3/pack.cpp
  src/models/h3/request.cpp
  src/models/h3/cache.cpp
  src/models/h3/codecs.cpp
  src/models/h3/codecopsd.cpp
  src/models/h3/prompt_format.cpp
  src/models/h3/refmod_build.cpp
  src/models/h3/pipeline.cpp
  src/models/h3/pipeline/encode.cpp
  src/models/h3/pipeline/inpaint.cpp
  src/models/h3/pipeline/upscale.cpp
)
target_link_libraries(tela_h3_pipeline PUBLIC tela_h3_dit tela_h3_video_vae tela_h3_audio_vae tela_h3_latent_upscaler tela_qwen3vl tela_engine_util)
target_include_directories(tela_h3_pipeline SYSTEM PRIVATE third_party)
target_compile_definitions(tela_h3_pipeline PRIVATE TELA_STATIC TELA_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
if(_tela_cg_dir)
  target_include_directories(tela_h3_pipeline SYSTEM PRIVATE "${_tela_cg_dir}/include")
  target_compile_definitions(tela_h3_pipeline PRIVATE TELA_HAVE_CODEC_GAZER=1)
  target_link_libraries(tela_h3_pipeline PUBLIC
    "${_tela_cg_dir}/lib/libavformat${_tela_cg_ext}"
    "${_tela_cg_dir}/lib/libavcodec${_tela_cg_ext}"
    "${_tela_cg_dir}/lib/libavutil${_tela_cg_ext}"
  )
  if(UNIX)
    target_link_libraries(tela_h3_pipeline PUBLIC m pthread)
  elseif(WIN32)
    # libavutil's av_get_random_seed() calls the Windows BCrypt API.
    target_link_libraries(tela_h3_pipeline PUBLIC bcrypt)
  endif()
endif()
tela_apply_warnings(tela_h3_pipeline)

add_library(tela_engine_core_obj OBJECT
  src/engine/engine.cpp
)
target_link_libraries(tela_engine_core_obj PUBLIC tela_engine_util)
target_compile_definitions(tela_engine_core_obj PRIVATE TELA_STATIC)
tela_apply_warnings(tela_engine_core_obj)

add_library(tela_engine_core STATIC $<TARGET_OBJECTS:tela_engine_core_obj> src/engine/c_api.cpp)
target_link_libraries(tela_engine_core PUBLIC tela_engine_util)
target_compile_definitions(tela_engine_core PUBLIC TELA_STATIC)
tela_apply_warnings(tela_engine_core)

add_library(tela_engine_deps INTERFACE)
target_link_libraries(tela_engine_deps INTERFACE tela_h3_pipeline tela_seedvr2 tela_relayvsr tela_ideogram4 tela_engine_util)

add_library(tela_engine STATIC $<TARGET_OBJECTS:tela_engine_core_obj> src/engine/registry.cpp src/engine/c_api.cpp)
target_link_libraries(tela_engine PUBLIC tela_engine_deps)
target_compile_definitions(tela_engine PUBLIC TELA_STATIC)
tela_apply_warnings(tela_engine)

add_library(tela SHARED $<TARGET_OBJECTS:tela_engine_core_obj> src/engine/registry.cpp src/engine/c_api.cpp)
target_include_directories(tela PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(tela PRIVATE tela_engine_deps)
target_compile_definitions(tela PRIVATE TELA_BUILDING_SHARED)
tela_apply_warnings(tela)
if(UNIX AND NOT APPLE)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/tela.map" "{\n  global: tela_*;\n  local: *;\n};\n")
  target_link_options(tela PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/tela.map")
  set_target_properties(tela PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
endif()

add_library(tela_w4a4 SHARED
  src/core/check.cpp
  ${_tela_os_sources}
  src/kernels/linear/int4_quant.cu
  src/kernels/linear/int4_gemm.cu
  src/kernels/linear/w4a8_gemm.cu
  src/kernels/linear/blas.cpp
  src/kernels/linear/blas_sm75.cu
  src/kernels/linear/w4a4_c.cu
)
target_compile_definitions(tela_w4a4 PRIVATE TELA_W4A4_BUILDING_SHARED)
target_include_directories(tela_w4a4
  PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
  PRIVATE src
)
target_include_directories(tela_w4a4 SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(tela_w4a4 PRIVATE CUDA::cublasLt)
if(WIN32)
  target_link_libraries(tela_w4a4 PRIVATE shell32)
endif()
tela_apply_warnings(tela_w4a4)
set_target_properties(tela_w4a4 PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
if(UNIX AND NOT APPLE)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/tela_w4a4.map" "{\n  global: tela_w4a4_*; tela_w4a8_*;\n  local: *;\n};\n")
  target_link_options(tela_w4a4 PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/tela_w4a4.map")
  set_target_properties(tela_w4a4 PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
endif()

add_library(tela_cli_support STATIC
  apps/tela/render_spec.cpp
  apps/tela/serve/jobs.cpp
  apps/tela/serve/routes.cpp
  apps/tela/serve/http.cpp
  apps/tela/preview.cpp
)
target_include_directories(tela_cli_support PUBLIC ${PROJECT_SOURCE_DIR}/apps/tela)
target_include_directories(tela_cli_support SYSTEM PUBLIC ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(tela_cli_support PUBLIC tela_engine httplib::httplib)
tela_apply_warnings(tela_cli_support)

add_executable(tela-cli
  apps/tela/main.cpp
  apps/tela/render.cpp
  apps/tela/quantize.cpp
  apps/tela/refmod.cpp
)
set_target_properties(tela-cli PROPERTIES OUTPUT_NAME tela)
target_link_libraries(tela-cli PRIVATE tela_cli_support)
if(MSVC)
  target_sources(tela-cli PRIVATE apps/tela/tela.manifest)
endif()

add_executable(tela-validate apps/validate/main.cpp)
set(_tela_apps tela-cli tela-validate)

if(TARGET CUDA::nvml)
  add_executable(tela-bench apps/bench/main.cpp)
  target_link_libraries(tela-bench PRIVATE CUDA::nvml)
  file(GLOB_RECURSE tela_vendored CONFIGURE_DEPENDS RELATIVE ${PROJECT_SOURCE_DIR}
    third_party/*.cu third_party/*.cuh third_party/*.cpp third_party/*.cc third_party/*.h third_party/*.hpp third_party/*.inl)
  list(FILTER tela_vendored EXCLUDE REGEX "^third_party/(nlohmann|cutlass)/")
  list(APPEND tela_vendored "third_party/cutlass/ (CUTLASS headers: the INT8 GEMM)")
  set(tela_vendored_lines "")
  foreach(path ${tela_vendored})
    string(APPEND tela_vendored_lines "\"${path}\",\n")
  endforeach()
  file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/vendored.inc CONTENT "${tela_vendored_lines}" @ONLY)
  target_include_directories(tela-bench PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  list(APPEND _tela_apps tela-bench)
endif()

foreach(app ${_tela_apps})
  target_link_libraries(${app} PRIVATE tela_engine)
  tela_apply_warnings(${app})
  if(UNIX AND NOT APPLE)
    set_target_properties(${app} PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN")
  endif()
endforeach()

if(NOT WIN32 AND EXISTS "${PROJECT_SOURCE_DIR}/../tools/vram_balloon.cu")
  add_executable(vram_balloon "${PROJECT_SOURCE_DIR}/../tools/vram_balloon.cu")
  target_link_libraries(vram_balloon PRIVATE CUDA::cudart)
  tela_apply_warnings(vram_balloon)
endif()

install(TARGETS tela-cli RUNTIME DESTINATION bin)
install(TARGETS tela tela_w4a4
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)
install(DIRECTORY include/tela DESTINATION include)
install(DIRECTORY assets/ DESTINATION assets)
install(DIRECTORY presets/ DESTINATION presets)

if(TELA_ROOFLINE_BENCH)
  add_executable(test_kernels_roofline apps/bench/roofline.cu)
  target_include_directories(test_kernels_roofline PRIVATE ${PROJECT_SOURCE_DIR}/tests ${PROJECT_SOURCE_DIR}/apps/bench)
  target_include_directories(test_kernels_roofline SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
  target_link_libraries(test_kernels_roofline PRIVATE tela_gpu tela_kernels tela_h3_video_vae tela_h3_audio_vae tela_qwen3vl)
  tela_apply_warnings(test_kernels_roofline)
endif()

if(TELA_TESTS)
  enable_testing()

  if(TELA_ROOFLINE_BENCH)
    add_test(NAME kernels_roofline COMMAND test_kernels_roofline)
    set_tests_properties(kernels_roofline PROPERTIES LABELS "bench" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
  endif()

  add_library(tela_test_support INTERFACE)
  target_include_directories(tela_test_support INTERFACE
    ${PROJECT_SOURCE_DIR}/tests
    ${PROJECT_SOURCE_DIR}/apps/tela
    ${PROJECT_SOURCE_DIR}/apps/bench
  )
  target_include_directories(tela_test_support SYSTEM INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party
  )
  target_link_libraries(tela_test_support INTERFACE tela_gpu)

  function(tela_add_test label name rel_src)
    set(_full_src "${PROJECT_SOURCE_DIR}/${rel_src}")
    if(NOT EXISTS "${_full_src}")
      message(FATAL_ERROR "Missing test source: ${_full_src}")
    endif()
    add_executable(test_${name} "${_full_src}")
    target_link_libraries(test_${name} PRIVATE tela_test_support ${ARGN})
    tela_apply_warnings(test_${name})
    if(label STREQUAL "l0" AND NOT MSVC)
      target_compile_options(test_${name} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math,-ffp-contract=off>"
      )
    endif()
    add_test(NAME ${name} COMMAND test_${name})
    set_tests_properties(${name} PROPERTIES LABELS "${label}" SKIP_RETURN_CODE 77)
    if(label STREQUAL "cpu")
      if(TELA_SANITIZER OR CMAKE_CXX_FLAGS MATCHES "-fsanitize=")
        set_tests_properties(${name} PROPERTIES TIMEOUT 180)
      else()
        set_tests_properties(${name} PROPERTIES TIMEOUT 60)
      endif()
    elseif(label STREQUAL "l0")
      set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu TIMEOUT 120)
    elseif(label STREQUAL "l1")
      set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu)
    endif()
  endfunction()

  tela_add_test(cpu audio_vae_resample tests/cpu/audio_vae_resample.cpp tela_h3_audio_vae)
  tela_add_test(cpu bench_samples tests/cpu/bench_samples.cpp)
  tela_add_test(cpu cli_combinations tests/cpu/cli_combinations.cpp tela_cli_support)
  add_dependencies(test_cli_combinations tela-cli)
  tela_add_test(cpu concurrency tests/cpu/concurrency.cpp tela_cli_support)
  tela_add_test(cpu core_arena tests/cpu/core_arena.cpp tela_core)
  tela_add_test(cpu core_duty tests/cpu/core_duty.cpp tela_core)
  tela_add_test(cpu core_fetch tests/cpu/core_fetch.cpp tela_core)
  tela_add_test(cpu core_log tests/cpu/core_log.cpp tela_core)
  tela_add_test(cpu core_oom_report tests/cpu/core_oom_report.cpp tela_core)
  tela_add_test(cpu core_os tests/cpu/core_os.cpp tela_core)
  add_test(NAME os_cgroup_mem_info COMMAND test_core_os --cgroup-only)
  set_tests_properties(os_cgroup_mem_info PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  tela_add_test(cpu core_perf tests/cpu/core_perf.cpp tela_core)
  tela_add_test(cpu core_safetensors tests/cpu/core_safetensors.cpp tela_core)
  tela_add_test(cpu engine_banner tests/cpu/engine_banner.cpp tela_engine_util)
  tela_add_test(cpu engine_cache tests/cpu/engine_cache.cpp tela_engine)
  tela_add_test(cpu engine_codecopsd tests/cpu/engine_codecopsd.cpp tela_engine)
  tela_add_test(cpu engine_failfast_guards tests/cpu/engine_failfast_guards.cpp tela_engine)
  add_dependencies(test_engine_failfast_guards tela-cli)
  tela_add_test(cpu engine_geometry tests/cpu/engine_geometry.cpp tela_engine)
  tela_add_test(cpu engine_inpaint tests/cpu/engine_inpaint.cpp tela_engine)
  tela_add_test(cpu engine_interactions tests/cpu/engine_interactions.cpp tela_cli_support)
  tela_add_test(cpu engine_media tests/cpu/engine_media.cpp tela_engine_util)
  tela_add_test(cpu engine_modalities_samplers tests/cpu/engine_modalities_samplers.cpp tela_engine)
  tela_add_test(cpu sampler_oracle tests/cpu/sampler_oracle.cpp tela_h3_dit tela_engine)
  tela_add_test(cpu engine_options tests/cpu/engine_options.cpp tela_cli_support)
  add_dependencies(test_engine_options tela-cli)
  tela_add_test(cpu engine_output_name tests/cpu/engine_output_name.cpp tela_cli_support)
  tela_add_test(cpu engine_pack tests/cpu/engine_pack.cpp tela_engine)
  tela_add_test(cpu engine_preview tests/cpu/engine_preview.cpp tela_cli_support)
  tela_add_test(cpu engine_registry tests/cpu/engine_registry.cpp tela_engine)
  tela_add_test(cpu engine_request tests/cpu/engine_request.cpp tela_engine)
  tela_add_test(cpu engine_serve tests/cpu/engine_serve.cpp tela_cli_support)
  tela_add_test(cpu serve_auth tests/cpu/serve_auth.cpp tela_cli_support)
  add_dependencies(test_serve_auth tela-cli)
  tela_add_test(cpu engine_switch_cpu tests/cpu/engine_switch_cpu.cpp tela_engine_util)
  tela_add_test(cpu gpu_pick tests/cpu/gpu_pick.cpp tela_gpu tela_engine)
  tela_add_test(cpu kernels_linear_int4_hsvd tests/cpu/kernels_linear_int4_hsvd.cpp tela_kernels)
  tela_add_test(cpu kernels_nvfp4_format tests/cpu/kernels_nvfp4_format.cpp tela_kernels tela_engine)
  tela_add_test(cpu kernels_w4a4_c tests/cpu/kernels_w4a4_c.cpp tela_kernels tela_w4a4)
  tela_add_test(cpu spectral_trace tests/cpu/spectral_trace.cpp tela_h3_dit tela_engine)
  tela_add_test(cpu layout_regroup tests/cpu/layout_regroup.cpp tela_h3_dit)
  tela_add_test(cpu lora_universal tests/cpu/lora_universal.cpp tela_lora tela_h3_dit)
  tela_add_test(cpu model_anyflow2 tests/cpu/model_anyflow2.cpp tela_h3_dit tela_engine)
  tela_add_test(cpu model_blob_store tests/cpu/model_blob_store.cpp tela_common tela_h3_pipeline)
  tela_add_test(cpu model_controlnet tests/cpu/model_controlnet.cpp tela_h3_dit tela_engine)
  tela_add_test(cpu model_dial tests/cpu/model_dial.cpp tela_h3_dit tela_cli_support)
  tela_add_test(cpu model_modulation tests/cpu/model_modulation.cpp tela_h3_dit tela_engine)
  tela_add_test(cpu model_nvfp4_cache tests/cpu/model_nvfp4_cache.cpp tela_h3_dit tela_engine)
  tela_add_test(cpu model_pdd tests/cpu/model_pdd.cpp tela_h3_dit tela_engine tela_qwen3vl)
  tela_add_test(cpu model_pih3_adapter tests/cpu/model_pih3_adapter.cpp tela_h3_dit tela_engine)
  tela_add_test(cpu model_refmod tests/cpu/model_refmod.cpp tela_h3_dit tela_engine)
  tela_add_test(cpu model_w4a4_checkpoint tests/cpu/model_w4a4_checkpoint.cpp tela_h3_dit)
  tela_add_test(cpu h3_unpruned_adaln tests/cpu/h3_unpruned_adaln.cpp tela_h3_dit)
  if(TELA_SANITIZER OR CMAKE_CXX_FLAGS MATCHES "-fsanitize=")
    set_tests_properties(h3_unpruned_adaln PROPERTIES TIMEOUT 1200)
  endif()
  tela_add_test(cpu plan_make tests/cpu/plan_make.cpp tela_plan tela_engine)
  tela_add_test(cpu plato_key tests/cpu/plato_key.cpp tela_common tela_qwen3vl tela_engine)
  tela_add_test(cpu text_encoder_nvfp4 tests/cpu/text_encoder_nvfp4.cpp tela_qwen3vl tela_engine)
  tela_add_test(cpu text_encoder_tokenizer tests/cpu/text_encoder_tokenizer.cpp tela_h3_pipeline tela_qwen3vl)
  tela_add_test(cpu text_encoder_tokens tests/cpu/text_encoder_tokens.cpp tela_h3_pipeline tela_qwen3vl)
  tela_add_test(cpu text_encoder_w4a8 tests/cpu/text_encoder_w4a8.cpp tela_qwen3vl tela_engine)
  tela_add_test(cpu vae_fit tests/cpu/vae_fit.cpp tela_h3_video_vae)
  tela_add_test(cpu vae_image tests/cpu/vae_image.cpp tela_h3_video_vae tela_cli_support)
  tela_add_test(cpu h3_preview_tae tests/cpu/h3_preview_tae.cpp tela_h3_video_vae tela_h3_pipeline tela_engine tela_cli_support)
  tela_add_test(cpu vram_pick tests/cpu/vram_pick.cpp tela_vram)
  tela_add_test(cpu spill_file_lifecycle_and_stale_sweep tests/cpu/spill_file.cpp tela_core)
  tela_add_test(cpu safetensors_prefix_filter tests/cpu/safetensors_prefix_filter.cpp tela_core)
  tela_add_test(cpu tokenizer_gemma tests/cpu/tokenizer_gemma.cpp tela_common)
  tela_add_test(cpu regressions_v0518 tests/cpu/regressions_v0518.cpp tela_qwen3vl tela_cli_support)
  add_dependencies(test_regressions_v0518 tela-cli)
  tela_add_test(cpu convrot_quant_ssot tests/cpu/convrot_quant_ssot.cpp tela_common)
  tela_add_test(cpu asym_w4a8_decode tests/cpu/asym_w4a8_decode.cpp tela_h3_dit)
  tela_add_test(cpu seedvr2_probe_and_validation tests/cpu/seedvr2_probe_and_validation.cpp tela_seedvr2)
  tela_add_test(cpu seedvr2_window_and_chunk tests/cpu/seedvr2_window_and_chunk.cpp tela_seedvr2)
  tela_add_test(cpu relayvsr_probe_and_validation tests/cpu/relayvsr_probe_and_validation.cpp tela_relayvsr)
  tela_add_test(cpu relayvsr_schedule_and_rope tests/cpu/relayvsr_schedule_and_rope.cpp tela_relayvsr)
  tela_add_test(cpu upscaler_cli_and_policy tests/cpu/upscaler_cli_and_policy.cpp tela_cli_support)
  tela_add_test(cpu residency tests/cpu/residency.cpp tela_vram)
  tela_add_test(cpu health_residency tests/cpu/health_residency.cpp tela_cli_support)
  tela_add_test(cpu latent_upscaler_cpu tests/cpu/latent_upscaler_cpu.cpp tela_cli_support)
  tela_add_test(cpu ideogram4_cpu tests/cpu/ideogram4_cpu.cpp tela_ideogram4)
  tela_add_test(cpu stack_headroom tests/cpu/stack_headroom.cpp tela_cli_support)
  tela_add_test(cpu fuzz_corpus_replay tests/fuzz/fuzz_corpus_replay.cpp tela_cli_support tela_h3_audio_vae)
  target_compile_definitions(test_fuzz_corpus_replay PRIVATE TELA_FUZZ_CORPUS_DIR="${PROJECT_SOURCE_DIR}/tests/fuzz/corpus")
  tela_add_test(cpu c_abi_concurrency tests/cpu/c_abi_concurrency.cpp tela tela_w4a4)
  if(UNIX AND NOT APPLE)
    set_target_properties(test_c_abi_concurrency PROPERTIES BUILD_RPATH "$ORIGIN")
  elseif(WIN32)
    set_tests_properties(c_abi_concurrency PROPERTIES
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:tela>;PATH=path_list_prepend:$<TARGET_FILE_DIR:tela_w4a4>"
    )
  endif()

  add_executable(test_c_abi_smoke tests/cpu/c_abi_smoke.c)
  target_link_libraries(test_c_abi_smoke PRIVATE tela tela_w4a4)
  set_target_properties(test_c_abi_smoke PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
  if(TELA_SANITIZER STREQUAL "asan" AND NOT MSVC)
    # c_abi_smoke.c still compiles as strict C11, while linking with the C++ driver provides UBSan vptr runtime for libtela.so.
    set_target_properties(test_c_abi_smoke PROPERTIES LINKER_LANGUAGE CXX)
  endif()
  if(MSVC)
    target_compile_options(test_c_abi_smoke PRIVATE /TC /W4 /WX)
  else()
    target_compile_options(test_c_abi_smoke PRIVATE -Wall -Wextra -Werror -pedantic)
  endif()
  if(UNIX AND NOT APPLE)
    set_target_properties(test_c_abi_smoke PROPERTIES BUILD_RPATH "$ORIGIN")
  endif()
  add_test(NAME c_abi_smoke COMMAND test_c_abi_smoke)
  set_tests_properties(c_abi_smoke PROPERTIES LABELS "cpu" SKIP_RETURN_CODE 77 TIMEOUT 60)
  if(WIN32)
    set_tests_properties(c_abi_smoke PROPERTIES
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:tela>;PATH=path_list_prepend:$<TARGET_FILE_DIR:tela_w4a4>"
    )
  endif()

  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_custom_target(test_abi_exports DEPENDS tela tela_w4a4)
  add_test(NAME abi_exports
    COMMAND ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/../scripts/check_abi.py"
            --lib "$<TARGET_FILE:tela>" --manifest "${PROJECT_SOURCE_DIR}/../scripts/abi_exports_tela.txt"
            --lib "$<TARGET_FILE:tela_w4a4>" --manifest "${PROJECT_SOURCE_DIR}/../scripts/abi_exports_w4a4.txt"
  )
  set_tests_properties(abi_exports PROPERTIES LABELS "cpu" TIMEOUT 60)

  set_tests_properties(
    c_abi_concurrency
    cli_combinations
    concurrency
    core_log
    core_os
    engine_interactions
    engine_output_name
    engine_preview
    engine_serve
    health_residency
    lora_universal
    model_blob_store
    model_nvfp4_cache
    regressions_v0518
    serve_auth
    stack_headroom
    tokenizer_gemma
    upscaler_cli_and_policy
    h3_preview_tae
    PROPERTIES LABELS "cpu;mt"
  )

  tela_add_test(l0 basis_head tests/l0/basis_head.cu tela_h3_dit)
  tela_add_test(l0 seedvr2_ops tests/l0/seedvr2_ops.cpp tela_seedvr2)
  tela_add_test(l0 seedvr2_color_fix tests/l0/seedvr2_color_fix.cpp tela_seedvr2)
  tela_add_test(l0 seedvr2_vae tests/l0/seedvr2_vae.cpp tela_seedvr2)
  tela_add_test(l0 seedvr2_dit_and_graph tests/l0/seedvr2_dit_and_graph.cpp tela_seedvr2)
  tela_add_test(l0 kernels_attn_window2d tests/l0/kernels_attn_window2d.cpp tela_kernels)
  tela_add_test(l0 relayvsr_ops tests/l0/relayvsr_ops.cpp tela_relayvsr)
  tela_add_test(l0 relayvsr_dit_and_flash_vae tests/l0/relayvsr_dit_and_flash_vae.cpp tela_relayvsr)
  tela_add_test(l0 ideogram4_attn_d256 tests/l0/ideogram4_attn_d256.cpp tela_ideogram4)
  tela_add_test(l0 ideogram4_ops_and_vae tests/l0/ideogram4_ops_and_vae.cpp tela_ideogram4)
  tela_add_test(l0 ideogram4_dit_and_graph tests/l0/ideogram4_dit_and_graph.cpp tela_ideogram4)
  tela_add_test(l0 core_heap tests/l0/core_heap.cu tela_core)
  tela_add_test(l0 core_heap_alloc tests/l0/core_heap_alloc.cpp tela_core)
  tela_add_test(l0 core_heap_lifecycle tests/l0/core_heap_lifecycle.cpp tela_engine)
  tela_add_test(l0 core_io tests/l0/core_io.cu tela_core)
  tela_add_test(l0 engine_switch_lifecycle tests/l0/engine_switch_lifecycle.cpp tela_engine_core)
  tela_add_test(l0 gpu_read tests/l0/gpu_read.cpp tela_gpu)
  tela_add_test(l0 kernels_attn_fp4 tests/l0/kernels_attn_fp4.cpp tela_kernels)
  tela_add_test(l0 kernels_attn_quad_overflow tests/l0/kernels_attn_quad_overflow.cpp tela_kernels)
  tela_add_test(l0 kernels_attn_reblock_large tests/l0/kernels_attn_reblock_large.cpp tela_kernels)
  tela_add_test(l0 kernels_conv_prepare tests/l0/kernels_conv_prepare.cpp tela_kernels)
  tela_add_test(l0 kernels_controlnet tests/l0/kernels_controlnet.cpp tela_h3_dit)
  tela_add_test(l0 kernels_embed tests/l0/kernels_embed.cpp tela_kernels tela_h3_dit)
  tela_add_test(l0 kernels_flash tests/l0/kernels_flash.cpp tela_kernels)
  tela_add_test(l0 kernels_fuzz tests/l0/kernels_fuzz.cpp tela_kernels)
  tela_add_test(l0 kernels_hessian_gptq tests/l0/kernels_hessian_gptq.cpp tela_kernels tela_h3_dit)
  tela_add_test(l0 kernels_spectral tests/l0/kernels_spectral.cpp tela_common)
  tela_add_test(l0 kernels_linear_bf16 tests/l0/kernels_linear_bf16.cu tela_kernels)
  tela_add_test(l0 kernels_linear_calibrate_int4 tests/l0/kernels_linear_calibrate_int4.cpp tela_kernels)
  tela_add_test(l0 kernels_linear_int4 tests/l0/kernels_linear_int4.cpp tela_kernels)
  tela_add_test(l0 kernels_linear_int8 tests/l0/kernels_linear_int8.cpp tela_kernels)
  tela_add_test(l0 kernels_linear_matrix tests/l0/kernels_linear_matrix.cpp tela_kernels)
  tela_add_test(l0 kernels_linear_norm tests/l0/kernels_linear_norm.cpp tela_kernels)
  tela_add_test(l0 kernels_linear_nvfp4 tests/l0/kernels_linear_nvfp4.cpp tela_kernels tela_qwen3vl)
  tela_add_test(l0 kernels_linear_w4a8 tests/l0/kernels_linear_w4a8.cu tela_kernels)
  tela_add_test(l0 kernels_norm tests/l0/kernels_norm.cpp tela_kernels)
  tela_add_test(l0 kernels_pdl_graph tests/l0/kernels_pdl_graph.cpp tela_kernels)
  tela_add_test(l0 lora_fold_universal tests/l0/lora_fold_universal.cu tela_lora tela_h3_dit)
  tela_add_test(l0 lora_branch_universal tests/l0/lora_branch_universal.cu tela_lora tela_h3_dit)
  tela_add_test(l0 lora_h3_lifecycle tests/l0/lora_h3_lifecycle.cu tela_lora tela_h3_dit)
  tela_add_test(l0 model_branch_heap tests/l0/model_branch_heap.cpp tela_h3_dit)
  tela_add_test(l0 model_cuda_graph tests/l0/model_cuda_graph.cpp tela_h3_dit)
  tela_add_test(l0 model_sampler tests/l0/model_sampler.cpp tela_h3_dit)
  tela_add_test(l0 h3_tae_gpu tests/l0/h3_tae_gpu.cpp tela_h3_video_vae)
  tela_add_test(l0 preview_defer_sync tests/l0/preview_defer_sync.cpp tela_cli_support)
  tela_add_test(l0 plan_cache_war tests/l0/plan_cache_war.cu tela_plan)
  tela_add_test(l0 model_weight_backing tests/l0/model_weight_backing.cpp tela_h3_dit)
  tela_add_test(l0 nn_primitives tests/l0/nn_primitives.cpp tela_nn)
  tela_add_test(l0 nvfp4_bf16_dequant tests/l0/nvfp4_bf16_dequant.cpp tela_qwen3vl)
  tela_add_test(l0 plato_key_gpu tests/l0/plato_key_gpu.cpp tela_common)
  tela_add_test(l0 ring_dual_lease tests/l0/ring_dual_lease.cu tela_core)
  tela_add_test(l0 text_encoder_kernels tests/l0/text_encoder_kernels.cpp tela_qwen3vl)
  tela_add_test(l0 vae_dec_attn tests/l0/vae_dec_attn.cpp tela_h3_video_vae)
  tela_add_test(l0 vae_dec_fp16 tests/l0/vae_dec_fp16.cpp tela_h3_video_vae)
  tela_add_test(l0 head_group_attn tests/l0/head_group_attn.cu tela_kernels tela_nn tela_lora tela_plan)
  tela_add_test(l0 heap_fold_spill_under_cgroup tests/l0/heap_fold_spill_under_cgroup.cu tela_core tela_vram)
  tela_add_test(l0 kernels_gqa_flash tests/l0/kernels_gqa_flash.cu tela_kernels)
  tela_add_test(l0 kernels_int8_rope tests/l0/kernels_int8_rope.cu tela_kernels)
  tela_add_test(l0 kernels_philox tests/l0/kernels_philox.cu tela_kernels)
  tela_add_test(l0 kernels_w4a8_moe tests/l0/kernels_w4a8_moe.cu tela_gpu)
  tela_add_test(l0 kernels_asym_w4a8 tests/l0/kernels_asym_w4a8.cu tela_gpu)
  tela_add_test(l0 h3_latent_upscaler tests/l0/latent_upscaler_gpu.cu tela_h3_latent_upscaler)
  tela_add_test(l0 guidance_kernels tests/l0/guidance_kernels.cpp tela_common)
  tela_add_test(l0 wan_vae_ops tests/l0/wan_vae_ops.cpp tela_wan_vae)
  tela_add_test(l0 audio_vae_conv1d tests/l0/audio_vae_conv1d.cpp tela_h3_audio_vae)
  tela_add_test(l0 video_vae_patch_and_conv3d tests/l0/video_vae_patch_and_conv3d.cpp tela_h3_video_vae)
  tela_add_test(l0 residency_and_graph_parity tests/l0/residency_and_graph_parity.cpp tela_seedvr2 tela_core)

  add_executable(test_w4a4_c_gpu tests/l0/w4a4_c_gpu.cpp)
  target_include_directories(test_w4a4_c_gpu PRIVATE ${PROJECT_SOURCE_DIR}/tests)
  target_include_directories(test_w4a4_c_gpu SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(test_w4a4_c_gpu PRIVATE tela_w4a4 CUDA::cudart)
  tela_apply_warnings(test_w4a4_c_gpu)
  if(NOT MSVC)
    target_compile_options(test_w4a4_c_gpu PRIVATE -fno-fast-math -ffp-contract=off)
  endif()
  if(UNIX AND NOT APPLE)
    set_target_properties(test_w4a4_c_gpu PROPERTIES BUILD_RPATH "$ORIGIN")
  endif()
  add_test(NAME w4a4_c_gpu COMMAND test_w4a4_c_gpu)
  set_tests_properties(w4a4_c_gpu PROPERTIES LABELS "l0" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 120)
  if(WIN32)
    set_tests_properties(w4a4_c_gpu PROPERTIES
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:tela_w4a4>"
    )
  endif()

  set_tests_properties(
    head_group_attn
    kernels_attn_quad_overflow
    kernels_attn_reblock_large
    kernels_attn_window2d
    kernels_flash
    kernels_linear_bf16
    kernels_linear_calibrate_int4
    kernels_linear_int4
    kernels_linear_int8
    kernels_linear_matrix
    kernels_linear_norm
    kernels_linear_w4a8
    kernels_norm
    kernels_spectral
    plan_cache_war
    seedvr2_vae
    vae_dec_attn
    PROPERTIES LABELS "l0;sanitizer_fast"
  )

  tela_add_test(l1 audio_vae_decode tests/l1/audio_vae_decode.cpp tela_h3_audio_vae)
  tela_add_test(l1 audio_vae_encode tests/l1/audio_vae_encode.cpp tela_h3_audio_vae)
  tela_add_test(l1 core_ring tests/l1/core_ring.cu tela_core)
  tela_add_test(l1 engine_render tests/l1/engine_render.cpp tela_engine)
  tela_add_test(l1 kernels_attn_dense tests/l1/kernels_attn_dense.cpp tela_kernels)
  tela_add_test(l1 kernels_attn_reblock tests/l1/kernels_attn_reblock.cpp tela_kernels)
  tela_add_test(l1 kernels_attn_spark tests/l1/kernels_attn_spark.cpp tela_kernels)
  tela_add_test(l1 kernels_conv_convolve tests/l1/kernels_conv_convolve.cpp tela_kernels)
  tela_add_test(l1 kernels_embed_golden tests/l1/kernels_embed_golden.cpp tela_kernels tela_h3_dit)
  tela_add_test(l1 kernels_linear_bf16_golden tests/l1/kernels_linear_bf16_golden.cu tela_kernels)
  tela_add_test(l1 kernels_linear_int8_golden tests/l1/kernels_linear_int8_golden.cpp tela_kernels)
  tela_add_test(l1 kernels_norm_golden tests/l1/kernels_norm_golden.cpp tela_kernels)
  tela_add_test(l1 model_block tests/l1/model_block.cpp tela_h3_dit tela_engine)
  tela_add_test(l1 model_controlnet_oracle tests/l1/model_controlnet_oracle.cpp tela_h3_dit tela_engine)
  tela_add_test(l1 controlnet_reload tests/l1/controlnet_reload.cpp tela_engine)
  tela_add_test(l1 controlnet_stream_parity tests/l1/controlnet_stream_parity.cpp tela_h3_dit tela_engine)
  tela_add_test(l1 model_load tests/l1/model_load.cpp tela_h3_dit)
  tela_add_test(l1 model_lora_fold tests/l1/model_lora_fold.cu tela_h3_dit)
  tela_add_test(l1 model_reuse tests/l1/model_reuse.cpp tela_h3_dit tela_engine)
  tela_add_test(l1 nvfp4_parity tests/l1/nvfp4_parity.cpp tela_h3_dit)
  tela_add_test(l1 plan_cache tests/l1/plan_cache.cu tela_plan)
  tela_add_test(l1 text_encoder_bf16_parity tests/l1/text_encoder_bf16_parity.cpp tela_qwen3vl)
  tela_add_test(l1 text_encoder_encode tests/l1/text_encoder_encode.cpp tela_h3_pipeline tela_qwen3vl)
  tela_add_test(l1 text_encoder_layer tests/l1/text_encoder_layer.cpp tela_qwen3vl)
  tela_add_test(l1 text_encoder_nvfp4_parity tests/l1/text_encoder_nvfp4_parity.cpp tela_h3_pipeline tela_qwen3vl)
  tela_add_test(l1 text_encoder_vision tests/l1/text_encoder_vision.cpp tela_qwen3vl)
  tela_add_test(l1 text_encoder_w4a8_parity tests/l1/text_encoder_w4a8_parity.cpp tela_h3_pipeline tela_qwen3vl)
  tela_add_test(l1 text_encoder_weights tests/l1/text_encoder_weights.cpp tela_qwen3vl)
  tela_add_test(l1 vae_decode tests/l1/vae_decode.cpp tela_h3_video_vae)
  tela_add_test(l1 vae_encode tests/l1/vae_encode.cpp tela_h3_video_vae)
  tela_add_test(l1 vae_image_decode tests/l1/vae_image_decode.cpp tela_h3_video_vae tela_engine)
  tela_add_test(l1 branch_heap_lifecycle tests/l1/branch_heap_lifecycle.cu tela_h3_dit tela_engine)
  tela_add_test(l1 qwen3vl_prefix_hotswap tests/l1/qwen3vl_prefix_hotswap.cu tela_h3_pipeline tela_qwen3vl tela_engine)
  tela_add_test(l1 vae_blend_per_batch tests/l1/vae_blend_per_batch.cu tela_h3_video_vae)
  tela_add_test(l1 wan_vae_parity tests/l1/wan_vae_parity.cpp tela_wan_vae)
  tela_add_test(l1 h3_latent_upscaler_parity tests/l1/latent_upscaler_parity.cpp tela_h3_latent_upscaler)
endif()
