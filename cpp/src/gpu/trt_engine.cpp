#include "gpu/trt_engine.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

#include "gpu/cuda_status.h"
#include "yaml_value.h"

namespace {

constexpr std::array<std::string_view, 3> kNames{"boxes", "images", "scores"};

class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cerr << "TensorRT: " << message << '\n';
    }
};

std::vector<char> bytes_of(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw ConfigError(path + ": " + std::generic_category().message(errno));
    }
    std::vector<char> bytes(
        static_cast<std::size_t>(std::max<std::streamoff>(file.tellg(), 0)));
    file.seekg(0);
    if (!file.read(bytes.data(), std::ssize(bytes))) {
        throw ConfigError(path + ": the file cannot be read.");
    }
    return bytes;
}

nvinfer1::ICudaEngine* load(nvinfer1::IRuntime* runtime, const std::string& path) {
    const std::vector<char> bytes = bytes_of(path);
    if (runtime == nullptr) throw std::runtime_error("TensorRT cannot be started.");
    auto* engine = runtime->deserializeCudaEngine(bytes.data(), bytes.size());
    if (engine == nullptr) {
        throw ConfigError(path +
                          ": TensorRT cannot load this engine. Build it with "
                          "export.build_engine, with this version of TensorRT and on "
                          "this GPU.");
    }
    return engine;
}

void check_names(const nvinfer1::ICudaEngine& engine, const std::string& path) {
    std::vector<std::string> names;
    std::string all;
    for (int index = 0; index < engine.getNbIOTensors(); ++index) {
        names.emplace_back(engine.getIOTensorName(index));
        all += (all.empty() ? "" : ", ") + names.back();
    }
    std::ranges::sort(names);
    if (!std::ranges::equal(names, kNames)) {
        throw ConfigError(path + ": the engine has the tensors " + all +
                          "; it must have images, boxes and scores.");
    }
}

std::size_t count_of(const std::vector<std::int64_t>& shape) {
    std::size_t count = 1;
    for (const std::int64_t side : shape) count *= static_cast<std::size_t>(side);
    return count;
}

// The values of one picture of a batch.
std::vector<float> part_of(const PinnedArray<float>& array, std::size_t picture,
                           std::size_t batch) {
    const auto values = array.values();
    const std::size_t each = values.size() / batch;
    const auto part = values.subspan(picture * each, each);
    return {part.begin(), part.end()};
}

}  // namespace

TrtEngine::Tensor TrtEngine::connect(const char* name) const {
    const nvinfer1::Dims dims = engine_->getTensorShape(name);
    const int count = std::max(dims.nbDims, 0);
    std::vector<std::int64_t> shape(dims.d, dims.d + count);
    const bool fixed = !shape.empty() &&
                       std::ranges::all_of(shape, [](auto side) { return side > 0; });
    if (!fixed || engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
        throw ConfigError(std::string("The C++ program needs an engine whose ") + name +
                          " are float32 of one fixed shape.");
    }
    GpuArray<float> on_gpu(count_of(shape));
    if (!context_->setTensorAddress(name, on_gpu.data())) {
        throw std::runtime_error(std::string("TensorRT refuses the memory of ") + name +
                                 ".");
    }
    return {std::move(shape), std::move(on_gpu)};
}

TrtEngine::TrtEngine(const std::string& path)
    : logger_(std::make_unique<Logger>()),
      runtime_(nvinfer1::createInferRuntime(*logger_)),
      engine_(load(runtime_.get(), path)),
      context_((check_names(*engine_, path), engine_->createExecutionContext())),
      stream_(new_stream()),
      images_(context_ ? connect("images")
                       : throw std::runtime_error("TensorRT cannot make room for the "
                                                  "engine on the GPU.")),
      boxes_(connect("boxes")),
      scores_(connect("scores")),
      boxes_on_host_(count_of(boxes_.shape)),
      scores_on_host_(count_of(scores_.shape)) {
    if (boxes_.shape.front() != images_.shape.front() ||
        scores_.shape.front() != images_.shape.front()) {
        throw ConfigError(path +
                          ": images, boxes and scores of the engine must hold the "
                          "same number of pictures.");
    }
}

// The memory is freed after this, so nothing may still be running.
TrtEngine::~TrtEngine() { static_cast<void>(cudaStreamSynchronize(stream_.get())); }

void TrtEngine::submit() const {
    if (!context_->enqueueV3(stream_.get())) {
        throw std::runtime_error("TensorRT could not run the engine.");
    }
}

void TrtEngine::copy_out() const {
    const auto copy = [this](const PinnedArray<float>& to,
                             const GpuArray<float>& from) {
        check_cuda(cudaMemcpyAsync(to.data(), from.data(), to.bytes(),
                                   cudaMemcpyDeviceToHost, stream_.get()));
    };
    copy(boxes_on_host_, boxes_.on_gpu);
    copy(scores_on_host_, scores_.on_gpu);
}

void TrtEngine::wait() const { check_cuda(cudaStreamSynchronize(stream_.get())); }

std::vector<RawOutputs> TrtEngine::fetch(std::size_t pictures) const {
    std::vector<RawOutputs> outputs;
    for (std::size_t picture = 0; picture < pictures; ++picture) {
        outputs.push_back({part_of(boxes_on_host_, picture, batch()),
                           part_of(scores_on_host_, picture, batch())});
    }
    return outputs;
}
