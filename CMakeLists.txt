cmake_minimum_required(VERSION 3.24)
project(vllm_strix LANGUAGES CXX HIP)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES "gfx1151")
endif()

# The ROCm SDK torch loads at runtime (see rocm102.pth in the venv). Link the same HIP runtime.
set(ROCM_SDK_DEVEL "/home/caf/rocm10.2/lib/python3.12/site-packages/_rocm_sdk_devel" CACHE PATH "")
set(ROCM_SDK_CORE "/home/caf/rocm10.2/lib/python3.12/site-packages/_rocm_sdk_core" CACHE PATH "")
list(APPEND CMAKE_PREFIX_PATH "${ROCM_SDK_DEVEL}/lib/cmake" "${ROCM_SDK_DEVEL}" "${ROCM_SDK_CORE}/lib/cmake" "${ROCM_SDK_CORE}")
# Prefer _rocm_sdk_devel when initialized (has headers + bitcode); fall back to _rocm_sdk_core.
if(EXISTS "${ROCM_SDK_DEVEL}/lib/llvm/amdgcn/bitcode")
  set(STRIX_ROCM_TOOL_ROOT "${ROCM_SDK_DEVEL}")
else()
  set(STRIX_ROCM_TOOL_ROOT "${ROCM_SDK_CORE}")
endif()

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(Threads REQUIRED)
find_package(hip CONFIG REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# NO_EXTRAS disables GCC -flto so CXX objects (g++) link cleanly with HIP objects (AMD clang++).
pybind11_add_module(_C MODULE NO_EXTRAS
  csrc/bindings.cpp
  csrc/usb4/tbstream_set.cpp
  csrc/usb4/channel.hip
  csrc/engram/reader.hip
  csrc/kernels/bind.cpp
  csrc/kernels/w4.hip
    csrc/kernels/w3.hip
  csrc/kernels/w8.hip
  csrc/kernels/dense_wmma.hip
  csrc/kernels/moe_wmma.hip
  csrc/kernels/moe_w4a4.hip
  csrc/kernels/mxfp4.hip
  csrc/kernels/nvfp4.hip
  csrc/kernels/moe_bf16.hip
  csrc/kernels/iq.hip
  csrc/kernels/gemv_skinny.hip
  csrc/kernels/mhc.hip
  csrc/kernels/indexer.hip
  csrc/kernels/attn_prefill.hip
  csrc/kernels/sparse_mla.hip
  csrc/kernels/qsa_gqa.hip
)
target_include_directories(_C PRIVATE csrc)
target_include_directories(_C SYSTEM PRIVATE "${ROCM_SDK_DEVEL}/include" "${ROCM_SDK_CORE}/include")
target_compile_definitions(_C PRIVATE __HIP_PLATFORM_AMD__=1)
# -ffp-contract=off keeps every multiply-add as written, so results do not depend on what the
# compiler fuses (libhalo makes the same choice for reproducibility).
target_compile_options(_C PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffp-contract=off --rocm-path=${STRIX_ROCM_TOOL_ROOT}>)
target_link_libraries(_C PRIVATE "${ROCM_SDK_CORE}/lib/libamdhip64.so.7" Threads::Threads)
set_target_properties(_C PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  BUILD_RPATH "${ROCM_SDK_CORE}/lib"
  INSTALL_RPATH "${ROCM_SDK_CORE}/lib"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/vllm_strix")
