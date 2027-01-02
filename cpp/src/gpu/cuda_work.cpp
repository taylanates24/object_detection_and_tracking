#include "gpu/cuda_work.h"

#include <cstdint>
#include <stdexcept>

#include "gpu/cuda_status.h"
#include "yaml_value.h"

namespace {

ModelSpec supported_model(const std::string& path) {
    ModelSpec model = read_model(path);
    check_supported(model, path);
    return model;
}

// A shape as Python writes it.
std::string text_of(const std::vector<std::int64_t>& shape) {
    std::string text;
    for (const std::int64_t side : shape) {
        text += (text.empty() ? "" : ", ") + std::to_string(side);
    }
    return "(" + text + ")";
}

void check_engine(const TrtEngine& engine, const ModelSpec& model,
                  const DetectorConfig& config) {
    // the engine says how many pictures a run takes
    const std::vector<std::int64_t> expected{static_cast<std::int64_t>(engine.batch()),
                                             3, model.height, model.width};
    if (engine.input_shape() == expected && engine.classes() == model.classes.size()) {
        return;
    }
    throw ConfigError(config.engine + " takes images of shape " +
                      text_of(engine.input_shape()) + " and gives " +
                      std::to_string(engine.classes()) + " scores for a box; " +
                      config.model + " says " + text_of(expected) + " and " +
                      std::to_string(model.classes.size()) + " classes.");
}

}  // namespace

CudaWork::CudaWork(const DetectorConfig& config)
    : model_(supported_model(config.model)),
      engine_(config.engine),
      preprocessor_((check_engine(engine_, model_, config), model_), engine_.batch(),
                    engine_.stream(), engine_.input()) {}

// The graph and the memory go after this, so nothing may still be running.
CudaWork::~CudaWork() { static_cast<void>(cudaStreamSynchronize(engine_.stream())); }

void CudaWork::queue() {
    preprocessor_.queue();
    engine_.submit();
    engine_.copy_out();
}

void CudaWork::capture() {
    graph_.emplace(engine_.stream(), [this] { queue(); });
}

void CudaWork::launch() {
    if (!graph_) throw std::logic_error("nothing was captured");
    graph_->launch();
}

std::vector<float> CudaWork::input() const {
    const auto pixels = static_cast<std::size_t>(model_.height) *
                        static_cast<std::size_t>(model_.width);
    std::vector<float> values(engine_.batch() * pixels * 3);
    check_cuda(cudaMemcpy(values.data(), engine_.input(), values.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return values;
}
