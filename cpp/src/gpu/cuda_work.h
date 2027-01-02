// The work of a picture with TensorRT and CUDA, for a `Detector`.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <vector>

#include "config.h"
#include "detector.h"
#include "gpu/cuda_graph.h"
#include "gpu/cuda_preprocess.h"
#include "gpu/trt_engine.h"
#include "model.h"

class CudaWork : public GpuWork {
public:
    // Loads the model of the `detector` section. Stops with a ConfigError if the files
    // do not belong together or this program cannot run the model.
    explicit CudaWork(const DetectorConfig& config);
    ~CudaWork() override;

    Size input_size() const override { return {model_.height, model_.width}; }
    std::size_t classes() const override { return engine_.classes(); }
    std::size_t batch() const override { return engine_.batch(); }
    // The name of every label, as the definition file of the model says.
    const std::vector<std::string>& class_names() const { return model_.classes; }
    void stage(std::span<const Picture> pictures) override {
        preprocessor_.stage(pictures);
    }
    void queue() override;
    void capture() override;
    void launch() override;
    void forget() override { graph_.reset(); }
    void wait() override { engine_.wait(); }
    std::vector<RawOutputs> fetch(std::size_t pictures) override {
        return engine_.fetch(pictures);
    }

    // The input of the model as the last run read it, the whole batch, for the tests.
    std::vector<float> input() const;

private:
    ModelSpec model_;
    TrtEngine engine_;
    CudaPreprocessor preprocessor_;
    std::optional<CudaGraph> graph_;  // last: it goes before the memory it works on
};
