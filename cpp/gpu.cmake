# The parts that need CUDA and TensorRT. There is no CI for them: scripts/gpu_check.sh
# builds and tests them.
set(SORT_CUDA_DIR "" CACHE PATH "The folder with include/ and lib/ of CUDA 13 and NVRTC")
set(SORT_TENSORRT_INCLUDE "" CACHE PATH "The folder of NvInfer.h")
set(SORT_TENSORRT_LIB "" CACHE PATH "The folder of libnvinfer.so.11, as in the Python package")

find_path(CUDA_INCLUDE cuda_runtime.h PATHS ${SORT_CUDA_DIR}/include NO_DEFAULT_PATH
                                                                      REQUIRED)
find_path(TENSORRT_INCLUDE NvInfer.h PATHS ${SORT_TENSORRT_INCLUDE} NO_DEFAULT_PATH REQUIRED)
find_library(CUDART cudart PATHS ${SORT_CUDA_DIR}/lib NO_DEFAULT_PATH REQUIRED)
find_library(NVRTC nvrtc PATHS ${SORT_CUDA_DIR}/lib NO_DEFAULT_PATH REQUIRED)
find_library(NVRTC_BUILTINS nvrtc-builtins PATHS ${SORT_CUDA_DIR}/lib NO_DEFAULT_PATH REQUIRED)
find_library(NVINFER libnvinfer.so.11 PATHS ${SORT_TENSORRT_LIB} NO_DEFAULT_PATH REQUIRED)

# The program compiles the kernel when it starts, so it holds the text of it.
set(RESIZE_CU_FILE ${PROJECT_SOURCE_DIR}/../motkit/detection/resize.cu)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${RESIZE_CU_FILE})
file(READ ${RESIZE_CU_FILE} RESIZE_CU)
configure_file(src/gpu/resize_source.cpp.in resize_source.cpp @ONLY)

add_library(
  sort_gpu STATIC
  src/gpu/cuda_graph.cpp
  src/gpu/cuda_kernel.cpp
  src/gpu/cuda_preprocess.cpp
  src/gpu/cuda_work.cpp
  src/gpu/trt_engine.cpp
  ${PROJECT_BINARY_DIR}/resize_source.cpp)
target_include_directories(sort_gpu SYSTEM PUBLIC ${CUDA_INCLUDE} ${TENSORRT_INCLUDE})
# NVRTC looks for its builtins only when it runs, so the linker must not drop them.
target_link_libraries(
  sort_gpu PUBLIC sort_cpu ${NVINFER} ${CUDART} ${NVRTC} -Wl,--push-state,--no-as-needed
                  ${NVRTC_BUILTINS} -Wl,--pop-state)

add_executable(run_model tools/gpu/run_model.cpp)
target_include_directories(run_model PRIVATE tools)
target_link_libraries(run_model PRIVATE sort_gpu)

# The program itself.
if(SORT_VIDEO)
  add_executable(inference src/main.cpp)
  target_link_libraries(inference PRIVATE sort_gpu sort_video)
endif()
