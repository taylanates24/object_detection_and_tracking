#include "resample.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {

constexpr double kOne = 1 << kPrecisionBits;

// As Pillow rounds, also below zero, where `lround` gives something else.
int rounded(double value) {
    return static_cast<int>(value + 0.5);  // NOLINT(bugprone-incorrect-roundings)
}

// The weights before they are rounded: the height of the triangle over every pixel.
std::vector<double> triangle(int first, int count, double center, double inverse) {
    std::vector<double> heights;
    heights.reserve(static_cast<std::size_t>(count));
    for (int offset = 0; offset < count; ++offset) {
        const double distance = std::abs((offset + first - center + 0.5) * inverse);
        heights.push_back(std::max(1.0 - distance, 0.0));
    }
    return heights;
}

}  // namespace

Weights weight_table(int size, int new_size) {
    const double scale = static_cast<double>(size) / new_size;
    const double support = std::max(scale, 1.0);  // half the width of the triangle
    const double inverse = 1.0 / support;
    Weights table{static_cast<int>(std::ceil(support)) * 2 + 1, {}, {}};
    for (int index = 0; index < new_size; ++index) {
        const double center = (index + 0.5) * scale;
        const int first = std::max(rounded(center - support), 0);
        const int end = std::min(rounded(center + support), size);
        const auto heights = triangle(first, end - first, center, inverse);
        double total = 0;
        for (const double height : heights) total += height;
        table.bounds.insert(table.bounds.end(), {first, end - first});
        for (const double height : heights) {
            table.weights.push_back(rounded(height / total * kOne));
        }
        const auto rows = static_cast<std::size_t>(index) + 1;
        table.weights.resize(rows * static_cast<std::size_t>(table.taps), 0);
    }
    return table;
}

bool vertical_first(const Size& old_size, const Size& new_size) {
    const int less_height = old_size.height - new_size.height;
    const int less_width = old_size.width - new_size.width;
    return less_height > 0 && less_height > less_width * 2;
}

std::vector<float> value_table(double divide_by) {
    const auto divisor = static_cast<float>(divide_by);
    std::vector<float> values;
    values.reserve(256);
    for (int pixel = 0; pixel < 256; ++pixel) {
        values.push_back(static_cast<float>(pixel) / divisor);
    }
    return values;
}
