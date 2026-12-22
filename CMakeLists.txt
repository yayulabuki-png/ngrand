cmake_minimum_required(VERSION 3.20)
project(PianoSSM VERSION 0.1.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---- core engine (shared by Standalone and VST3) ------------------------------------------------
add_library(pssm_core STATIC
  src/core/cpu_features.cpp
  src/core/ssm_model.cpp
  src/core/ssm_kernel_scalar.cpp
  src/core/ssm_kernel_avx2.cpp
  src/core/ssm_net.cpp
  src/core/midi_state.cpp
  src/core/synth.cpp)
target_include_directories(pssm_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/core>
  $<INSTALL_INTERFACE:include>)

# Only the SIMD translation unit is compiled for AVX2/FMA3. Never -march=native / global /arch:AVX2:
# the build machine and the user's CPU differ, and the runtime CPUID check selects the kernel.
if(MSVC)
  set_source_files_properties(src/core/ssm_kernel_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  target_compile_options(pssm_core PRIVATE /W4 /fp:precise /permissive-)
else()
  set_source_files_properties(src/core/ssm_kernel_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  target_compile_options(pssm_core PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
endif()

# Position-independent code so the static library can be linked into shared plugins (VST3 etc.)
set_target_properties(pssm_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---- tests --------------------------------------------------------------------------------------
option(PSSM_BUILD_TESTS "Build engine tests" ON)
if(PSSM_BUILD_TESTS)
  add_executable(pssm_tests tests/test_main.cpp)
  target_link_libraries(pssm_tests PRIVATE pssm_core)
  enable_testing()
  # Default models path is build/models; override with --models on the command line when needed
  add_test(NAME engine COMMAND pssm_tests --models ${CMAKE_BINARY_DIR}/models)
endif()

# ---- optional install (headers + static lib) ----------------------------------------------------
include(GNUInstallDirs)
install(TARGETS pssm_core
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY src/core/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/pssm
  FILES_MATCHING PATTERN "*.h")


# ---- optional Windows standalone workstation UI ------------------------------------------------
option(PSSM_BUILD_STANDALONE "Build the native Windows workstation application" \${WIN32})
if(WIN32 AND PSSM_BUILD_STANDALONE)
  add_executable(ngrand_standalone WIN32 src/app/win32_main.cpp)
  target_link_libraries(ngrand_standalone PRIVATE pssm_core winmm comdlg32)
  target_compile_definitions(ngrand_standalone PRIVATE UNICODE _UNICODE)
  if(MSVC)
    target_compile_options(ngrand_standalone PRIVATE /W4 /permissive-)
  endif()
endif()
