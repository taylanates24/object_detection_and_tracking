// Things of the CUDA runtime that are given back when their owner goes. Nothing on a
// stream may still be using them then.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

#include "gpu/cuda_status.h"

// Calls a function of the runtime on a handle. There is nobody to tell of an error.
template <auto give_back>
struct GiveBack {
    template <typename Handle>
    void operator()(Handle* handle) const {
        static_cast<void>(give_back(handle));
    }
};

using GpuBlock = std::unique_ptr<void, GiveBack<cudaFree>>;
using HostBlock = std::unique_ptr<void, GiveBack<cudaFreeHost>>;
using Stream =
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, GiveBack<cudaStreamDestroy>>;

inline Stream new_stream() {
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream));
    return Stream(stream);
}

// Memory on the GPU for `count` values.
template <typename Value>
class GpuArray {
public:
    explicit GpuArray(std::size_t count) : count_(count) {
        void* address = nullptr;
        check_cuda(cudaMalloc(&address, count * sizeof(Value)));
        block_.reset(address);
    }

    // A copy of the values; it is there when this returns.
    explicit GpuArray(const std::vector<Value>& values) : GpuArray(values.size()) {
        check_cuda(cudaMemcpy(data(), values.data(), bytes(), cudaMemcpyHostToDevice));
    }

    Value* data() const { return static_cast<Value*>(block_.get()); }
    std::size_t bytes() const { return count_ * sizeof(Value); }

private:
    std::size_t count_;
    GpuBlock block_;
};

// Memory of the host that the GPU copies from and to on its own.
template <typename Value>
class PinnedArray {
public:
    explicit PinnedArray(std::size_t count) : count_(count) {
        void* address = nullptr;
        check_cuda(
            cudaHostAlloc(&address, count * sizeof(Value), cudaHostAllocDefault));
        block_.reset(address);
    }

    Value* data() const { return static_cast<Value*>(block_.get()); }
    std::size_t bytes() const { return count_ * sizeof(Value); }
    std::span<Value> values() const { return {data(), count_}; }

private:
    std::size_t count_;
    HostBlock block_;
};
