// What the detector found. Boxes are y1, x1, y2, x2 in pixels.
#pragma once

#include <array>
#include <cstdint>

using Box = std::array<double, 4>;

struct Detection {
    Box box;
    double score;
    std::int64_t label;
};
