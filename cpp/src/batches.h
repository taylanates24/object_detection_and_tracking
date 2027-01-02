// Groups the frames of a video into the runs of the detector.
#pragma once

#include <cstddef>
#include <exception>
#include <functional>
#include <opencv2/core.hpp>
#include <utility>
#include <vector>

class Batches {
public:
    // Returns the next frame, or a null pointer after the last one.
    using Take = std::function<cv::Mat*()>;

    // `size` is the number of frames of a batch, 1 or more.
    Batches(Take take, std::size_t size) : take_(std::move(take)), size_(size) {}

    // The frames of the next batch: as many as its size, or fewer at the end of the
    // video, before an error of taking and before a frame of another size. None after
    // the last frame. An error is thrown after the frames before it were returned.
    std::vector<cv::Mat*> next() {
        if (failed_) std::rethrow_exception(failed_);
        std::vector<cv::Mat*> frames;
        frames.reserve(size_);
        try {
            while (frames.size() < size_) {
                cv::Mat* frame =
                    carried_ != nullptr ? std::exchange(carried_, nullptr) : take_();
                if (frame == nullptr) break;
                if (!frames.empty() && frame->size() != frames.front()->size()) {
                    carried_ = frame;  // it begins the next batch
                    break;
                }
                frames.push_back(frame);
            }
        } catch (const std::exception&) {
            if (frames.empty()) throw;
            failed_ = std::current_exception();
        }
        return frames;
    }

private:
    Take take_;
    std::size_t size_;
    cv::Mat* carried_ = nullptr;  // taken, and of the next batch
    std::exception_ptr failed_;
};
