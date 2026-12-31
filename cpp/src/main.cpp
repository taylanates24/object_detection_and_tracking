// The C++ version of inference.py.
//
//   inference [--infer_cfg inference.yaml]
//
// --record times.json writes when every stage of every frame started and ended,
// --real-time takes the frames at the rate of the video and --no-overlap finishes a
// frame before the detector starts on the next one; all three are for measurements.

#include <cstddef>
#include <memory>
#include <span>
#include <utility>

#include "gpu/cuda_work.h"
#include "program.h"

namespace {

LoadedDetector load(const DetectorConfig& config) {
    auto work = std::make_unique<CudaWork>(config);
    LoadedDetector loaded{nullptr, work->class_names()};
    loaded.detector =
        std::make_unique<Detector>(std::move(work), config.score_threshold);
    return loaded;
}

}  // namespace

int main(int count, char** words) {
    return run_command_line({words, static_cast<std::size_t>(count)}, load);
}
