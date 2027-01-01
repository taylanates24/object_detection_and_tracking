#include "video.h"

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <format>
#include <system_error>

#include "nvenc_video.h"
#include "yaml_value.h"

namespace {

namespace fs = std::filesystem;

// The folder of a path as pathlib names it: "." for a name alone, and a slash at the
// end does not count.
fs::path parent_of(const std::string& path) {
    std::string name = path;
    while (name.size() > 1 && name.back() == '/') name.pop_back();
    const fs::path parent = fs::path(name).parent_path();
    return parent.empty() ? fs::path(".") : parent;
}

bool same_file(const std::string& first, const std::string& second) {
    std::error_code error;  // one of them is not there: they are not the same
    return fs::equivalent(first, second, error);
}

}  // namespace

double frame_rate(double reported, const std::string& path) {
    if (!(reported > 0 && std::isfinite(reported))) {
        throw VideoError(path + ": the frame rate reads as " + repr(Value{reported}) +
                         ", so the tracker cannot count time.");
    }
    return reported;
}

InputVideo::InputVideo(const std::string& path) : capture_(path) {
    if (!capture_.isOpened()) {
        throw VideoError(path + ": cannot be opened. Is the file there, and a video?");
    }
    fps_ = frame_rate(capture_.get(cv::CAP_PROP_FPS), path);
    size_ = {static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_WIDTH)),
             static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_HEIGHT))};
    frame_count_ = static_cast<std::int64_t>(capture_.get(cv::CAP_PROP_FRAME_COUNT));
}

void check_output(const std::optional<std::string>& path, const std::string& source) {
    if (!path) return;
    const fs::path parent = parent_of(*path);
    std::error_code error;
    if (!fs::is_directory(parent, error)) {
        throw VideoError(*path + ": there is no folder " + parent.string() + ".");
    }
    if (fs::is_directory(*path, error)) {
        throw VideoError(*path + ": this is a folder; name the output video.");
    }
    const bool exists = fs::exists(*path, error);
    if (exists && same_file(*path, source)) {
        throw VideoError(*path + ": this is the input video; it would be overwritten.");
    }
    const std::string target = exists ? *path : parent.string();
    if (::access(target.c_str(), W_OK) != 0) {
        throw VideoError(*path + ": no right to write here.");
    }
}

OutputVideo::OutputVideo(const std::string& path, const InputVideo& input)
    : writer_(path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), input.fps(),
              input.size()) {
    if (!writer_.isOpened()) {
        throw VideoError(std::format(
            "{}: cannot be written as a video at {:g} frames per second. Is it an "
            ".mp4?",
            path, input.fps()));
    }
}

std::unique_ptr<OutputFile> open_output(const std::string& path, VideoEncoder encoder,
                                        const InputVideo& input) {
    if (encoder == VideoEncoder::kNvenc) {
        return std::make_unique<NvencVideo>(path, input);
    }
    return std::make_unique<OutputVideo>(path, input);
}
