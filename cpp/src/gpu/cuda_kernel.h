// A kernel that is compiled with NVRTC when the program runs, for the GPU it runs on.
#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "gpu/cuda_memory.h"

class CudaKernel {
public:
    // `source` holds the kernel `name` as extern "C". Throws with the messages of the
    // compiler if it does not compile.
    CudaKernel(const std::string& source, const std::string& name,
               const std::vector<std::string>& options);

    // Queues a run of `blocks` blocks of `threads` threads. The arguments are copied
    // before the call returns; their types have to be those of the kernel.
    template <typename... Arguments>
    void launch(cudaStream_t stream, int blocks, int threads,
                std::tuple<Arguments...> arguments) const {
        std::apply(
            [&](Arguments&... values) {
                std::array<void*, sizeof...(Arguments)> addresses{
                    reinterpret_cast<void*>(&values)...};
                queue(stream, dim3(static_cast<unsigned>(blocks)),
                      dim3(static_cast<unsigned>(threads)), addresses.data());
            },
            arguments);
    }

private:
    void queue(cudaStream_t stream, dim3 blocks, dim3 threads, void** arguments) const;

    std::unique_ptr<std::remove_pointer_t<cudaLibrary_t>, GiveBack<cudaLibraryUnload>>
        library_;
    cudaKernel_t kernel_ = nullptr;  // belongs to the library
};
