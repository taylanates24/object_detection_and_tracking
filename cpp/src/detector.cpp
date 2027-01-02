#include "detector.h"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

std::vector<Detection> Started::detect() const {
    const RawOutputs& raw = outputs();
    const auto start = Stamps::Clock::now();
    auto found = postprocess({raw.boxes, raw.scores, detector_->work_->classes()},
                             scale_, detector_->score_threshold_);
    note(detector_->stamps_, Stage::kPostprocess, start);
    return found;
}

Detector::Detector(std::unique_ptr<GpuWork> work, double score_threshold,
                   bool one_piece)
    : work_(std::move(work)),
      score_threshold_(score_threshold),
      capturing_(one_piece) {}

Detector::~Detector() {
    try {
        wait();
    } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch)
        // it belongs to a picture nobody asks for
    }
}

void Detector::check(std::span<const Picture> pictures) const {
    if (pictures.empty() || pictures.size() > batch()) {
        throw std::invalid_argument("a run takes 1 to " + std::to_string(batch()) +
                                    " pictures, not " +
                                    std::to_string(pictures.size()));
    }
    const Size first = pictures.front().size;
    for (const Picture& picture : pictures) {
        check_picture(picture);
        if (picture.size.height != first.height || picture.size.width != first.width) {
            throw std::invalid_argument("the pictures of a run must have one size");
        }
    }
}

std::vector<Started> Detector::start(std::span<const Picture> pictures) {
    check(pictures);
    wait();  // the work below uses the same memory
    const Size size = pictures.front().size;
    prepare_for(size);
    auto at = Stamps::Clock::now();
    work_->stage(pictures);
    note(stamps_, Stage::kPreprocess, at);
    at = Stamps::Clock::now();
    if (captured_) {
        work_->launch();
    } else {
        work_->queue();
    }
    note(stamps_, Stage::kSubmit, at);
    const std::size_t count = pictures.size();
    if (stamps_ != nullptr) stamps_->ran(count, captured_);
    size_ = size;
    running_ = true;
    // deferred: it runs once, in the first `get`, which keeps the outputs or the error
    last_ = std::async(std::launch::deferred, [this, count] {
                return take(count);
            }).share();
    const Size input = work_->input_size();
    const Scale scale{static_cast<double>(input.width) / size.width,
                      static_cast<double>(input.height) / size.height};
    std::vector<Started> started;
    for (std::size_t place = 0; place < count; ++place) {
        started.push_back(Started(*this, last_, place, scale));
    }
    return started;
}

void Detector::wait() {
    if (running_) last_.get();
}

// The piece is right for one size of picture. It is made at the second one of a size,
// so that sizes that take turns do not make one for every picture.
void Detector::prepare_for(const Size& size) {
    const bool same =
        size_ && size_->height == size.height && size_->width == size.width;
    if (!same) {
        // before the memory that it works on is freed
        if (captured_) work_->forget();
        captured_ = false;
        size_.reset();
    } else if (!captured_ && capturing_) {
        capture();
    }
}

void Detector::capture() {
    try {
        work_->capture();
        captured_ = true;
    } catch (const std::runtime_error& error) {
        std::cerr << "WARNING: the work of a frame cannot be captured in a CUDA graph, "
                     "so it is queued step by step: "
                  << error.what() << '\n';
        capturing_ = false;
    }
}

std::vector<RawOutputs> Detector::take(std::size_t pictures) {
    running_ = false;  // also after an error: the next pictures can still be run
    const auto start = Stamps::Clock::now();
    work_->wait();
    std::vector<RawOutputs> outputs = work_->fetch(pictures);
    note(stamps_, Stage::kWait, start);
    return outputs;
}
