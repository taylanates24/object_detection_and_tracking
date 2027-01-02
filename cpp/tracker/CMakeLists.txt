# The tracker as a library of its own. It needs only the C++ standard library, and is
# built on its own, installed for find_package(motkit) or added with add_subdirectory.
cmake_minimum_required(VERSION 3.28)
project(motkit LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(motkit_tracker STATIC src/api.cpp src/assignment.cpp src/kalman.cpp
                                  src/matching.cpp src/tracker.cpp)
add_library(motkit::tracker ALIAS motkit_tracker)
set_target_properties(motkit_tracker PROPERTIES EXPORT_NAME tracker CXX_EXTENSIONS OFF)
target_compile_features(motkit_tracker PUBLIC cxx_std_20)
# a * b + c must not be contracted: the results are those of NumPy to the last bit.
target_compile_options(motkit_tracker PRIVATE -ffp-contract=off)
target_include_directories(
  motkit_tracker
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE src)

if(PROJECT_IS_TOP_LEVEL)
  include(GNUInstallDirs)
  install(TARGETS motkit_tracker EXPORT motkit_targets
          INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(DIRECTORY include/motkit DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  # It depends on no other package, so the exported targets are the whole config file.
  install(
    EXPORT motkit_targets
    NAMESPACE motkit::
    FILE motkit-config.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/motkit)
endif()
