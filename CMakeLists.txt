cmake_minimum_required(VERSION 3.22)
project(PianoSSM VERSION 0.2.0 LANGUAGES C CXX)

execute_process(
  COMMAND git rev-parse --short HEAD
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  OUTPUT_VARIABLE PSSM_GIT_COMMIT
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
if(NOT PSSM_GIT_COMMIT)
  set(PSSM_GIT_COMMIT "unknown")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PSSM_BUILD_TESTS "Build engine tests" ON)
option(PSSM_BUILD_JUCE_HOSTS "Build JUCE VST3 and Standalone products" ON)

# ---- portable DSP engine -----------------------------------------------------------------------
add_library(pssm_core STATIC
  src/core/cpu_features.cpp
  src/core/ssm_model.cpp
  src/core/model_bank.cpp
  src/core/ssm_kernel_scalar.cpp
  src/core/ssm_kernel_avx2.cpp
  src/core/ssm_net.cpp
  src/core/midi_state.cpp
  src/core/synth.cpp)
target_include_directories(pssm_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/core>
  $<INSTALL_INTERFACE:include>)

# Only the SIMD translation unit is compiled for AVX2/FMA3. Runtime CPUID chooses the kernel.
if(MSVC)
  set_source_files_properties(src/core/ssm_kernel_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  target_compile_options(pssm_core PRIVATE /W4 /fp:precise /permissive-)
else()
  set_source_files_properties(src/core/ssm_kernel_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  target_compile_options(pssm_core PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
endif()
set_target_properties(pssm_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---- engine tests -------------------------------------------------------------------------------
if(PSSM_BUILD_TESTS)
  add_executable(pssm_tests tests/test_main.cpp)
  target_link_libraries(pssm_tests PRIVATE pssm_core)
  enable_testing()
  add_test(NAME engine COMMAND pssm_tests --models ${CMAKE_BINARY_DIR}/models)
endif()

# ---- JUCE instrument targets --------------------------------------------------------------------
if(PSSM_BUILD_JUCE_HOSTS)
  include(FetchContent)
  FetchContent_Declare(
    JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG 9.0.7
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(JUCE)

  juce_add_plugin(PianoSSMPlugin
    COMPANY_NAME "Yayulabuki Lab"
    BUNDLE_ID "com.yayulabuki.pianossm"
    PLUGIN_MANUFACTURER_CODE Yabu
    PLUGIN_CODE Pssm
    PRODUCT_NAME "Piano-SSM"
    DESCRIPTION "Piano-SSM MIDI instrument"
    FORMATS VST3 Standalone
    IS_SYNTH TRUE
    NEEDS_MIDI_INPUT TRUE
    NEEDS_MIDI_OUTPUT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    COPY_PLUGIN_AFTER_BUILD FALSE
    VST3_CATEGORIES Instrument Synth)

  target_sources(PianoSSMPlugin PRIVATE
    src/plugin/PluginProcessor.cpp
    src/plugin/PluginEditor.cpp
    src/plugin/WindowsLoopbackCapture.cpp)
  target_include_directories(PianoSSMPlugin PRIVATE src/core src/plugin)
  if(WIN32)
    target_link_libraries(PianoSSMPlugin PRIVATE ole32 uuid)
  endif()
  target_link_libraries(PianoSSMPlugin PRIVATE
    pssm_core
    juce::juce_audio_utils
    juce::juce_recommended_config_flags
    juce::juce_recommended_warning_flags)
  target_compile_definitions(PianoSSMPlugin PRIVATE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
    PSSM_BUILD_VERSION=\"${PROJECT_VERSION}\"
    PSSM_BUILD_COMMIT=\"${PSSM_GIT_COMMIT}\")

  # Run the actual processor without an audio device to isolate the 44.1 -> 48 kHz
  # host-rate path. This target links the same processor/editor sources as the plug-in.
  if(PSSM_BUILD_TESTS)
    add_executable(pssm_host_tests
      tests/host_test.cpp
      src/plugin/PluginProcessor.cpp
      src/plugin/PluginEditor.cpp
      src/plugin/WindowsLoopbackCapture.cpp)
    target_include_directories(pssm_host_tests PRIVATE src/core src/plugin)
    if(WIN32)
      target_link_libraries(pssm_host_tests PRIVATE ole32 uuid)
    endif()
    target_link_libraries(pssm_host_tests PRIVATE
      pssm_core
      juce::juce_audio_utils
      juce::juce_recommended_config_flags
      juce::juce_recommended_warning_flags)
    target_compile_definitions(pssm_host_tests PRIVATE
      JucePlugin_Name="Piano-SSM"
      JUCE_WEB_BROWSER=0
      JUCE_USE_CURL=0
      JUCE_VST3_CAN_REPLACE_VST2=0
      PSSM_BUILD_VERSION=\"${PROJECT_VERSION}\"
      PSSM_BUILD_COMMIT=\"${PSSM_GIT_COMMIT}\")
  endif()

  # Load the actual VST3 bundle as a host and process MIDI through its exported factory.
  # This catches scan/instantiation failures that the in-process processor test cannot.
  if(PSSM_BUILD_TESTS)
    add_executable(pssm_vst3_load_test tests/vst3_load_test.cpp)
    target_link_libraries(pssm_vst3_load_test PRIVATE
      juce::juce_audio_utils
      juce::juce_recommended_config_flags
      juce::juce_recommended_warning_flags)
    target_compile_definitions(pssm_vst3_load_test PRIVATE
      JUCE_PLUGINHOST_VST3=1
      JUCE_WEB_BROWSER=0
      JUCE_USE_CURL=0)
    add_dependencies(pssm_vst3_load_test PianoSSMPlugin_VST3)
  endif()

  # The Standalone build discovers the single-file bank beside its executable. A VST3
  # copy is also staged beside the module; hosts that sandbox plug-ins can use the UI
  # bank browser and persist the selected bank path in plug-in state.
  set(PSSM_MODEL_BANK "${CMAKE_BINARY_DIR}/PianoSSM_Bank.pssmb")
  if(EXISTS "${PSSM_MODEL_BANK}")
    if(TARGET PianoSSMPlugin_Standalone)
      add_custom_command(TARGET PianoSSMPlugin_Standalone POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${PSSM_MODEL_BANK}" "$<TARGET_FILE_DIR:PianoSSMPlugin_Standalone>/PianoSSM_Bank.pssmb")
    endif()
    if(TARGET PianoSSMPlugin_VST3)
      add_custom_command(TARGET PianoSSMPlugin_VST3 POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory
                "$<TARGET_FILE_DIR:PianoSSMPlugin_VST3>/../Resources"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${PSSM_MODEL_BANK}"
                "$<TARGET_FILE_DIR:PianoSSMPlugin_VST3>/../Resources/PianoSSM_Bank.pssmb")
    endif()
  else()
    message(WARNING "PianoSSM_Bank.pssmb not found at configure time. Products will build, but load the bank with the UI browser.")
  endif()
endif()

# ---- optional install (headers + static library) ------------------------------------------------
include(GNUInstallDirs)
install(TARGETS pssm_core
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY src/core/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/pssm
  FILES_MATCHING PATTERN "*.h")
