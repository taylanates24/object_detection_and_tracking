cmake_minimum_required(VERSION 3.28)
project(sort_cpp LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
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
endif()

# The parts that need no GPU.
add_library(sort_cpu STATIC src/assignment.cpp src/kalman.cpp src/matching.cpp
                            src/postprocess.cpp src/resample.cpp src/tracker.cpp)
target_include_directories(sort_cpu PUBLIC src)
target_link_libraries(sort_cpu PUBLIC sort_options)

# The programs that tests/cpp calls, in the build directory itself.
foreach(tool assign postprocess resize_on_cpu track weights)
  add_executable(${tool} tools/${tool}.cpp)
  target_link_libraries(${tool} PRIVATE sort_cpu)
endforeach()
# It compiles detection/resize.cu, the kernel itself.
target_include_directories(resize_on_cpu PRIVATE ${PROJECT_SOURCE_DIR}/..)
