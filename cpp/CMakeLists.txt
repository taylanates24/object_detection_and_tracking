cmake_minimum_required(VERSION 3.28)
project(sort_cpp LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(SORT_GPU "Also build the parts that need CUDA and TensorRT" OFF)
option(SORT_SANITIZE "Stop at memory errors and undefined behaviour" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # for clang-tidy

# How all our own code is compiled. a * b + c must not be contracted: the results are
# compared with those of NumPy to the last bit.
add_library(sort_options INTERFACE)
target_compile_options(
  sort_options INTERFACE -ffp-contract=off -Wall -Wextra -Wpedantic -Wshadow -Wconversion
                         -Wsign-conversion)
if(SORT_SANITIZE)
  target_compile_options(
    sort_options INTERFACE -fsanitize=address,undefined -fno-sanitize-recover=all
                           -fno-omit-frame-pointer)
  target_link_options(sort_options INTERFACE -fsanitize=address,undefined)
  if(CMAKE_CXX_COMPILER_ID STREQUAL GNU)
    # With sanitizers GCC warns about the inside of std::regex, without a reason.
    target_compile_options(sort_options INTERFACE -Wno-maybe-uninitialized)
  endif()
endif()

# To build without the download, unpack it and give -DFETCHCONTENT_SOURCE_DIR_YAML-CPP.
include(FetchContent)
FetchContent_Declare(
  yaml-cpp
  URL https://github.com/jbeder/yaml-cpp/archive/refs/tags/yaml-cpp-0.9.0.tar.gz
  URL_HASH SHA256=25cb043240f828a8c51beb830569634bc7ac603978e0f69d6b63558dadefd49a
  EXCLUDE_FROM_ALL SYSTEM)
set(YAML_CPP_BUILD_CONTRIB OFF)
set(YAML_CPP_BUILD_TOOLS OFF)
FetchContent_MakeAvailable(yaml-cpp)
set_target_properties(yaml-cpp PROPERTIES COMPILE_WARNING_AS_ERROR OFF)

# The parts that need no GPU.
add_library(
  sort_cpu STATIC
  src/assignment.cpp
  src/config.cpp
  src/config_checks.cpp
  src/detector.cpp
  src/kalman.cpp
  src/matching.cpp
  src/model.cpp
  src/postprocess.cpp
  src/resample.cpp
  src/tracker.cpp
  src/yaml_scalar.cpp
  src/yaml_value.cpp)
target_include_directories(sort_cpu PUBLIC src)
target_link_libraries(sort_cpu PUBLIC sort_options yaml-cpp::yaml-cpp)

# The programs that tests/cpp calls, in the build directory itself.
foreach(tool assign detector_steps postprocess read_config resize_on_cpu track
             weights)
  add_executable(${tool} tools/${tool}.cpp)
  target_link_libraries(${tool} PRIVATE sort_cpu)
endforeach()
# It compiles detection/resize.cu, the kernel itself.
target_include_directories(resize_on_cpu PRIVATE ${PROJECT_SOURCE_DIR}/..)

if(SORT_GPU)
  include(gpu.cmake)
endif()
