// Pairs the rows of a matrix with its columns, for the tests.
//
//   assign rows columns
//
// The standard input is the matrix, as raw doubles. The output is a line `row column`
// for every pair.

#include <cstddef>
#include <exception>
#include <iostream>
#include <span>

#include "arrays.h"
#include "assignment.h"
#include "numbers.h"

int main(int count, char** words) try {
    const std::span<char*> arguments(words, static_cast<std::size_t>(count));
    if (arguments.size() != 3) {
        std::cerr << "usage: assign rows columns\n";
        return 2;
    }
    const auto rows = parse<std::size_t>(arguments[1]);
    const auto columns = parse<std::size_t>(arguments[2]);
    const Matrix values{rows, columns, read_array<double>(rows * columns)};
    for (const auto& [row, column] : best_assignment(values)) {
        std::cout << row << ' ' << column << '\n';
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "assign: " << error.what() << '\n';
    return 1;
}
