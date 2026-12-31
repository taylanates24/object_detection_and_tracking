#include "detector.h"

#include <exception>
#include <iostream>
#include <stdexcept>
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

Started Detector::start(const Picture& picture) {
    check_picture(picture);
    wait();  // the work below uses the same memory
    prepare_for(picture.size);
    auto at = Stamps::Clock::now();
    work_->stage(picture);
    note(stamps_, Stage::kPreprocess, at);
    at = Stamps::Clock::now();
    if (captured_) {
        work_->launch();
    } else {
        work_->queue();
    }
    note(stamps_, Stage::kSubmit, at);
    if (stamps_ != nullptr) stamps_->graphed(captured_);
    size_ = picture.size;
    running_ = true;
    // deferred: it runs once, in the first `get`, which keeps the outputs or the error
    last_ = std::async(std::launch::deferred, [this] { return take(); }).share();
    const Size input = work_->input_size();
    return {*this,
            last_,
            {static_cast<double>(input.width) / picture.size.width,
             static_cast<double>(input.height) / picture.size.height}};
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

RawOutputs Detector::take() {
    running_ = false;  // also after an error: the next picture can still be run
    const auto start = Stamps::Clock::now();
    work_->wait();
    RawOutputs outputs = work_->fetch();
    note(stamps_, Stage::kWait, start);
    return outputs;
}
