// Reads and checks the config file of the program, as config.py does.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "tracker.h"

// The `tracker` section.
struct Settings {
    TrackerConfig tracker;
    double keep_lost = 0.1;       // seconds for which a lost box is drawn
    std::int64_t skip_frame = 0;  // frames without detection after each one with it

    // Whether the detector runs on the frame with this number.
    bool detects_on(std::int64_t number) const {
        return number % (skip_frame + 1) == 0;
    }
};

// The `detector` section.
struct DetectorConfig {
    std::string model;   // the definition file of the model
    std::string engine;  // built from the exported model with export.build_engine
    double score_threshold;
};

// What writes the output video.
enum class VideoEncoder : std::uint8_t {
    kMp4v,   // MPEG-4 Part 2, on the CPU, as in Python
    kNvenc,  // H.264, on the video encoder of an NVIDIA GPU
};

struct Config {
    Settings tracking;
    DetectorConfig detector;
    std::string input_video;
    std::optional<std::string> output_video;  // none: no video is written
    VideoEncoder encoder = VideoEncoder::kMp4v;
};

// Every key but `save_video_encoder` and those of `tracker` must be there, and no
// other one. Stops with a ConfigError.
Config read_config(const std::string& path);
