# The tracker as a library of its own. It needs only the C++ standard library.
cmake_minimum_required(VERSION 3.28)
project(motkit LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(motkit_tracker STATIC src/assignment.cpp src/kalman.cpp src/matching.cpp
                                  src/tracker.cpp)
add_library(motkit::tracker ALIAS motkit_tracker)
set_target_properties(motkit_tracker PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(motkit_tracker PUBLIC cxx_std_20)
# a * b + c must not be contracted: the results are those of NumPy to the last bit.
target_compile_options(motkit_tracker PRIVATE -ffp-contract=off)
target_include_directories(motkit_tracker PRIVATE src)
