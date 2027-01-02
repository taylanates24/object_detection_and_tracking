// Runs a TensorRT engine of an exported model, as motkit/detection/trt_engine.py does.
// An engine file holds GPU code that is run as it is, so load only the engines you
// built yourself, with export.build_engine.
#pragma once

#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "detector.h"
#include "gpu/cuda_memory.h"

// The GPU memory of the input and the outputs, and the pinned memory that the outputs
// are copied into, are reserved once, when the engine is loaded.
class TrtEngine {
public:
    // Stops with a ConfigError if the file cannot be run.
    explicit TrtEngine(const std::string& path);
    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;
    ~TrtEngine();

    const std::vector<std::int64_t>& input_shape() const { return images_.shape; }
    std::size_t classes() const {
        return static_cast<std::size_t>(scores_.shape.back());
    }
    // Pictures of one run: the first side of every tensor.
    std::size_t batch() const {
        return static_cast<std::size_t>(images_.shape.front());
    }

    cudaStream_t stream() const { return stream_.get(); }  // on which the engine runs
    float* input() const { return images_.on_gpu.data(); }

    void submit() const;    // queues one run on what the input holds
    void copy_out() const;  // queues the copies of the outputs to the host
    void wait() const;      // until all that was queued is done
    // The outputs of the first `pictures` pictures, as `copy_out` brought them.
    std::vector<RawOutputs> fetch(std::size_t pictures) const;

private:
    // An input or an output: float32, on the GPU.
    struct Tensor {
        std::vector<std::int64_t> shape;
        GpuArray<float> on_gpu;
    };

    Tensor connect(const char* name) const;

    // in the order in which they need each other
    std::unique_ptr<nvinfer1::ILogger> logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    Stream stream_;
    Tensor images_;
    Tensor boxes_;
    Tensor scores_;
    PinnedArray<float> boxes_on_host_;
    PinnedArray<float> scores_on_host_;
};
