// Makes the input of a model on the GPU, from a picture in the memory of the host, as
// motkit/detection/cuda_preprocess.py does.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "gpu/cuda_kernel.h"
#include "gpu/cuda_memory.h"
#include "model.h"
#include "picture.h"
#include "resample.h"
#include "resize_arguments.h"

class CudaPreprocessor {
public:
    // `destination` is GPU memory for the input: 3 planes of the model's size for each
    // of the `batch` pictures. It and the stream must live as long as this.
    CudaPreprocessor(const ModelSpec& model, std::size_t batch, cudaStream_t stream,
                     float* destination);

    // Copies the pictures, 1 to `batch` of one size, into pinned memory, from where
    // `queue` sends them. What was queued before must be done. The memory is made at
    // the first picture of a size, black; a place without a picture keeps what it held.
    void stage(std::span<const Picture> pictures);

    // Queues the copy of the staged pictures to the GPU and the kernel. This is only
    // work of the GPU on fixed addresses, so a CUDA graph can capture it.
    void queue() const;

private:
    // The weights of one side, on the GPU.
    struct Side {
        explicit Side(const Weights& table)
            : bounds(table.bounds), weights(table.weights), taps(table.taps) {}
        ResizeSide addresses() const { return {bounds.data(), weights.data(), taps}; }

        GpuArray<int> bounds;
        GpuArray<int> weights;
        int taps;
    };
    // What pictures of one size need.
    struct Buffers {
        Buffers(const Size& old_size, const Size& new_size, std::size_t batch);
        Size size;
        PinnedArray<std::uint8_t> staging;
        GpuArray<std::uint8_t> picture;
        Side x;
        Side y;
    };

    Size input_;
    bool reverse_channels_;
    std::size_t batch_;
    cudaStream_t stream_;
    float* destination_;
    CudaKernel kernel_;
    GpuArray<float> values_;  // the value of the model for every value of a pixel
    std::optional<Buffers> buffers_;
};
