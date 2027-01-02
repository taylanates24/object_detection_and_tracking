cmake_minimum_required(VERSION 3.28)
project(sort_cpp LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(SORT_VIDEO "Also build what reads videos; it needs the libraries of libraries.sh" ON)
option(SORT_GPU "Also build the parts that need CUDA and TensorRT" OFF)
option(SORT_SANITIZE "Stop at memory errors and undefined behaviour" OFF)
option(SORT_THREAD_SANITIZE "Stop at data races between threads" OFF)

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

if(SORT_THREAD_SANITIZE)
  target_compile_options(sort_options INTERFACE -fsanitize=thread)
  target_link_options(sort_options INTERFACE -fsanitize=thread)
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

# The tracker, a library that is also built and used on its own. Here it is compiled
# with the warnings and the sanitizers of the rest.
add_subdirectory(tracker)
target_link_libraries(motkit_tracker PRIVATE sort_options)

# The parts that need no GPU.
add_library(
  sort_cpu STATIC
  src/config.cpp
  src/config_checks.cpp
  src/detector.cpp
  src/model.cpp
  src/postprocess.cpp
  src/resample.cpp
  src/stamps.cpp
  src/yaml_scalar.cpp
  src/yaml_value.cpp)
# tracker/src holds the headers of the core of the tracker, which the program uses.
target_include_directories(sort_cpu PUBLIC src tracker/src)
target_link_libraries(sort_cpu PUBLIC motkit::tracker sort_options yaml-cpp::yaml-cpp)

# The programs that tests/cpp calls, in the build directory itself.
foreach(tool assign detector_steps postprocess read_config resize_on_cpu track
             weights)
  add_executable(${tool} tools/${tool}.cpp)
  target_link_libraries(${tool} PRIVATE sort_cpu)
endforeach()
# The public tracker, linked to nothing else, for the tests, and the example of it.
add_executable(track_api tools/track_api.cpp)
target_link_libraries(track_api PRIVATE motkit::tracker sort_options)
add_executable(track_boxes examples/track_boxes.cpp)
target_link_libraries(track_boxes PRIVATE motkit::tracker sort_options)
# It compiles motkit/detection/resize.cu, the kernel itself.
target_include_directories(resize_on_cpu PRIVATE ${PROJECT_SOURCE_DIR}/..)

if(SORT_VIDEO)
  # OpenCV and GoogleTest as cpp/libraries.sh builds them. The frames that are read, drawn
  # and written are compared with those of cv2, so it is the version of its package.
  set(SORT_LIBRARIES "$ENV{SORT_LIBRARIES}" CACHE PATH "The folder that libraries.sh installs into")
  if(SORT_LIBRARIES)
    list(PREPEND CMAKE_PREFIX_PATH ${SORT_LIBRARIES}/ffmpeg ${SORT_LIBRARIES}/opencv
         ${SORT_LIBRARIES}/googletest)
  endif()
  find_package(OpenCV 5.1.0 EXACT REQUIRED COMPONENTS core imgproc videoio)
  find_package(Threads REQUIRED)
  # FFmpeg itself, the one that OpenCV uses, for NVENC.
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavcodec libavformat libavutil
                    libswscale)

  # Videos and the program around them; it needs no GPU either.
  add_library(sort_video STATIC src/drawing.cpp src/frames.cpp src/nvenc_video.cpp
                                src/program.cpp src/video.cpp)
  target_include_directories(sort_video SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(sort_video PUBLIC sort_cpu ${OpenCV_LIBS} Threads::Threads
                                          PkgConfig::FFMPEG)

  foreach(tool draw fake_program video_info)
    add_executable(${tool} tools/${tool}.cpp)
    target_link_libraries(${tool} PRIVATE sort_video)
  endforeach()

  # What only C++ can test: the threads and their queues.
  enable_testing()
  find_package(GTest 1.18 REQUIRED)
  include(GoogleTest)
  add_executable(test_frames tests/test_frames.cpp)
  target_link_libraries(test_frames PRIVATE sort_video GTest::gtest_main)
  gtest_discover_tests(test_frames PROPERTIES TIMEOUT 60)
  add_executable(test_batches tests/test_batches.cpp)
  target_link_libraries(test_batches PRIVATE sort_video GTest::gtest_main)
  gtest_discover_tests(test_batches PROPERTIES TIMEOUT 60)
endif()

if(SORT_GPU)
  include(gpu.cmake)
endif()
