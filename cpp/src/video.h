// Reads and writes video files, as video.py does.
#pragma once

#include <cstdint>
#include <opencv2/videoio.hpp>
#include <optional>
#include <stdexcept>
#include <string>

#include "frames.h"

class VideoError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The frames per second that a video says it has; stops if it does not tell.
double frame_rate(double reported, const std::string& path);

// An open video file.
class InputVideo : public FrameSource {
public:
    // Stops with a VideoError if it cannot be opened.
    explicit InputVideo(const std::string& path);

    double fps() const { return fps_; }
    cv::Size size() const { return size_; }
    // As the header of the file says, which may be wrong.
    std::int64_t frame_count() const { return frame_count_; }

    bool read(cv::Mat& frame) override { return capture_.read(frame); }

private:
    cv::VideoCapture capture_;
    double fps_ = 0;
    cv::Size size_;
    std::int64_t frame_count_ = 0;
};

// Stops if the output video could not be written; no file is touched. `source` is the
// input video, which must not be the output under any name.
void check_output(const std::optional<std::string>& path, const std::string& source);

// An mp4 file with the frame rate and size of the input. It is complete once this is
// gone.
class OutputVideo : public FrameSink {
public:
    OutputVideo(const std::string& path, const InputVideo& input);

    void write(const cv::Mat& frame) override { writer_.write(frame); }

private:
    cv::VideoWriter writer_;
};
