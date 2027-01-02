// What the kernel of motkit/detection/resize.cu is called with. The GPU and the test of
// the kernel on the CPU both take it from here, so the test covers the order and the
// types.
#pragma once

#include <tuple>

#include "resample.h"

inline constexpr int kResizeThreads = 256;  // of a block

// The blocks that have a thread for every pixel of the input of `count` pictures.
constexpr int resize_blocks(const Size& new_size, int count) {
    return (count * new_size.height * new_size.width + kResizeThreads - 1) /
           kResizeThreads;
}

// The `Weights` of one side, where the kernel can read them.
struct ResizeSide {
    const int* bounds;
    const int* weights;
    int taps;
};

struct ResizeJob {
    const unsigned char* pictures;  // one after the other
    int count;
    Size old_size;
    ResizeSide x;
    ResizeSide y;
    Size new_size;
    bool reverse_channels;
    const float* values;  // the value of the model for every value of a pixel
    float* planes;
};

inline auto resize_arguments(const ResizeJob& job) {
    const auto& [pictures, count, old_size, x, y, new_size, reverse, values, planes] =
        job;
    return std::tuple{pictures,
                      count,
                      old_size.height,
                      old_size.width,
                      x.bounds,
                      x.weights,
                      x.taps,
                      y.bounds,
                      y.weights,
                      y.taps,
                      new_size.height,
                      new_size.width,
                      static_cast<int>(vertical_first(old_size, new_size)),
                      static_cast<int>(reverse),
                      values,
                      planes};
}
