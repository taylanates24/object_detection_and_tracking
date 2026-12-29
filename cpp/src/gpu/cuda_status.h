// Checks what a call of the CUDA runtime returns.
#pragma once

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

class CudaError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

inline void check_cuda(cudaError_t status) {
    if (status == cudaSuccess) return;
    throw CudaError(std::string("CUDA failed: ") + cudaGetErrorName(status));
}
