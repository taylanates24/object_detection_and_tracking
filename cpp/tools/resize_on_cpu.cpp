// Runs the kernel of motkit/detection/resize.cu on the CPU, for the tests: the file
// itself is compiled here, and its threads run one after the other.
//
//   resize_on_cpu height width new_height new_width reverse_channels divide_by count
//
// The standard input is `count` pictures of that size, one after the other, the output
// the input of the model for them, raw floats.

#include <algorithm>
#include <cstddef>
#include <exception>
#include <iostream>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "arrays.h"
#include "numbers.h"
#include "resample.h"
#include "resize_arguments.h"

// What CUDA gives a kernel, with its names.
// NOLINTBEGIN(bugprone-reserved-identifier, readability-identifier-naming)
#define __device__
#define __global__
#define PRECISION_BITS kPrecisionBits
struct Index {
    int x;
};
static Index blockIdx;
static Index blockDim;
static Index threadIdx;
// NOLINTEND(bugprone-reserved-identifier, readability-identifier-naming)
using std::min;

#include "motkit/detection/resize.cu"

namespace {

// A GPU reads each argument as the type the kernel says, whatever it is given.
template <typename... Arguments>
constexpr bool fits_kernel(const std::tuple<Arguments...>* /*arguments*/) {
    return std::is_same_v<decltype(&resize_to_input), void (*)(Arguments...)>;
}
using KernelArguments = decltype(resize_arguments(std::declval<ResizeJob>()));
static_assert(fits_kernel(static_cast<const KernelArguments*>(nullptr)));

// Pictures of one size, one after the other.
struct Pictures {
    std::vector<unsigned char> bytes;
    int count;
    Size size;
};

std::vector<float> resize(const Pictures& from, const Size& new_size,
                          bool reverse_channels, double divide_by) {
    const auto& [pictures, count, old_size] = from;
    const Weights x = weight_table(old_size.width, new_size.width);
    const Weights y = weight_table(old_size.height, new_size.height);
    const std::vector<float> values = value_table(divide_by);
    const int pixels = new_size.height * new_size.width;
    std::vector<float> planes(static_cast<std::size_t>(count) *
                              static_cast<std::size_t>(pixels) * CHANNELS);
    const auto arguments =
        resize_arguments({pictures.data(),
                          count,
                          old_size,
                          {x.bounds.data(), x.weights.data(), x.taps},
                          {y.bounds.data(), y.weights.data(), y.taps},
                          new_size,
                          reverse_channels,
                          values.data(),
                          planes.data()});
    blockDim.x = kResizeThreads;
    // the last block is not full unless the pixels fill it, as on the GPU
    for (blockIdx.x = 0; blockIdx.x < resize_blocks(new_size, count); ++blockIdx.x) {
        for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x) {
            std::apply(resize_to_input, arguments);
        }
    }
    return planes;
}

}  // namespace

int main(int argc, char** argv) try {
    const std::span<char*> arguments(argv, static_cast<std::size_t>(argc));
    if (arguments.size() != 8) {
        std::cerr << "usage: resize_on_cpu height width new_height new_width "
                     "reverse_channels divide_by count\n";
        return 2;
    }
    const Size old_size{parse<int>(arguments[1]), parse<int>(arguments[2])};
    const Size new_size{parse<int>(arguments[3]), parse<int>(arguments[4])};
    const int count = parse<int>(arguments[7]);
    const auto bytes = static_cast<std::size_t>(count) *
                       static_cast<std::size_t>(old_size.height) *
                       static_cast<std::size_t>(old_size.width) * CHANNELS;
    write_array(resize({read_array<unsigned char>(bytes), count, old_size}, new_size,
                       parse<int>(arguments[5]) != 0, parse<double>(arguments[6])));
    return 0;
} catch (const std::exception& error) {
    std::cerr << "resize_on_cpu: " << error.what() << '\n';
    return 1;
}
