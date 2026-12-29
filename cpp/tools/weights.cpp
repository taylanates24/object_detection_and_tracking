// Writes the weights of the resize of one side of a picture, for the tests.
//
//   weights size new_size
//
// The output is raw 32 bit integers: the taps, the bounds and the weights.

#include <cstddef>
#include <exception>
#include <iostream>
#include <span>
#include <vector>

#include "arrays.h"
#include "numbers.h"
#include "resample.h"

int main(int count, char** words) try {
    const std::span<char*> arguments(words, static_cast<std::size_t>(count));
    if (arguments.size() != 3) {
        std::cerr << "usage: weights size new_size\n";
        return 2;
    }
    const Weights table =
        weight_table(parse<int>(arguments[1]), parse<int>(arguments[2]));
    write_array(std::vector<int>{table.taps});
    write_array(table.bounds);
    write_array(table.weights);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "weights: " << error.what() << '\n';
    return 1;
}
