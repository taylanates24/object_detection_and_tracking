// The work of a picture with TensorRT and CUDA, for a `Detector`.
#pragma once

#include <optional>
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
    // The name of every label, as the definition file of the model says.
    const std::vector<std::string>& class_names() const { return model_.classes; }
    void stage(const Picture& picture) override { preprocessor_.stage(picture); }
    void queue() override;
    void capture() override;
    void launch() override;
    void forget() override { graph_.reset(); }
    void wait() override { engine_.wait(); }
    RawOutputs fetch() override { return engine_.fetch(); }

    // The input of the model as the last run read it, for the tests.
    std::vector<float> input() const;

private:
    ModelSpec model_;
    TrtEngine engine_;
    CudaPreprocessor preprocessor_;
    std::optional<CudaGraph> graph_;  // last: it goes before the memory it works on
};
