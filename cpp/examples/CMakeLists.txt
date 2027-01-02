# Builds the example against an installed motkit, found with -DCMAKE_PREFIX_PATH, or,
# with -DMOTKIT_SOURCE=<cpp/tracker>, together with the library itself.
cmake_minimum_required(VERSION 3.28)
project(motkit_example LANGUAGES CXX)

set(MOTKIT_SOURCE "" CACHE PATH "The folder cpp/tracker, instead of an installed motkit")
if(MOTKIT_SOURCE)
  add_subdirectory(${MOTKIT_SOURCE} motkit)
else()
  find_package(motkit REQUIRED)
endif()

add_executable(track_boxes track_boxes.cpp)
target_link_libraries(track_boxes PRIVATE motkit::tracker)
