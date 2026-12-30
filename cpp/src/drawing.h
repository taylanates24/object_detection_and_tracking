// Draws tracks into a frame, as drawing.py does.
#pragma once

#include <cstdint>
#include <opencv2/core.hpp>
#include <span>
#include <string>
#include <string_view>

#include "tracker.h"

// The text of a track: its class, id and score.
std::string caption(std::string_view name, std::int64_t number, double score);

// Draws the box, class, id and score of every track into the image. The colour of a
// track follows its id.
void draw_tracks(cv::Mat& image, std::span<const Track> tracks,
                 std::span<const std::string> class_names);
