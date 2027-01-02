// One to one assignment with the largest total.
#pragma once

#include <cstddef>
#include <vector>

namespace motkit::core {

struct Pair {
    std::size_t row;
    std::size_t column;
};

// The value of giving a row to a column, one row after the other.
struct Matrix {
    std::size_t rows = 0;
    std::size_t columns = 0;
    std::vector<double> values;

    double operator()(std::size_t row, std::size_t column) const {
        return values[row * columns + column];
    }
};

// Pairs rows with columns so that the sum of the values is the largest one. There are
// as many pairs as the smaller side is long, ordered by row. The values are finite.
std::vector<Pair> best_assignment(const Matrix& values);

}  // namespace motkit::core
