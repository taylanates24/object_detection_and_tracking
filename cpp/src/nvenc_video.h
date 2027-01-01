// Writes H.264 with NVENC, the video encoder of NVIDIA GPUs, through FFmpeg itself:
// cv::VideoWriter cannot say in the file how the colours were converted.
#pragma once

#include <memory>
#include <opencv2/core.hpp>
#include <string>

#include "video.h"

// An mp4 file with the frame rate and size of the input; an odd side loses its last
// line of pixels, as with cv::VideoWriter.
class NvencVideo : public OutputFile {
public:
    // Stops with a VideoError if NVENC or the file cannot be opened. NVENC is opened
    // first, so an older file is left as it is on a computer without it.
    NvencVideo(const std::string& path, const InputVideo& input);
    ~NvencVideo() override;

    void write(const cv::Mat& frame) override;
    void close() override;

private:
    struct State;  // what FFmpeg holds
    std::unique_ptr<State> state_;
};
