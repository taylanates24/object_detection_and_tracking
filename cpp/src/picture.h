// A picture in the memory of the host, as OpenCV reads it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "resample.h"

struct Picture {
    std::span<const std::uint8_t> pixels;  // blue, green, red, row after row
    Size size;
};

// Stops unless there is a pixel and the memory is that of the size.
inline void check_picture(const Picture& picture) {
    const auto [height, width] = picture.size;
    if (height < 1 || width < 1) throw std::invalid_argument("a picture has no pixel");
    if (picture.pixels.size() !=
        static_cast<std::size_t>(height) * static_cast<std::size_t>(width) * 3) {
        throw std::invalid_argument("a picture is not as large as its size says");
    }
}
