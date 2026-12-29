// Makes detections from the outputs of a model, for the tests.
//
//   postprocess rows classes scale_x scale_y score_threshold
//
// The standard input is the boxes and then the scores, as raw floats. The output is a
// line `y1 x1 y2 x2 label score` for every detection.

#include "postprocess.h"

#include <cstddef>
#include <exception>
#include <iostream>
#include <span>

#include "arrays.h"
#include "numbers.h"

int main(int count, char** words) try {
    const std::span<char*> arguments(words, static_cast<std::size_t>(count));
    if (arguments.size() != 6) {
        std::cerr << "usage: postprocess rows classes scale_x scale_y threshold\n";
        return 2;
    }
    const auto rows = parse<std::size_t>(arguments[1]);
    const auto classes = parse<std::size_t>(arguments[2]);
    const Scale scale{parse<double>(arguments[3]), parse<double>(arguments[4])};
    const auto boxes = read_array<float>(rows * 4);
    const auto scores = read_array<float>(rows * classes);
    for (const Detection& found :
         postprocess({boxes, scores, classes}, scale, parse<double>(arguments[5]))) {
        for (const double side : found.box) std::cout << text_of(side) << ' ';
        std::cout << found.label << ' ' << text_of(found.score) << '\n';
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "postprocess: " << error.what() << '\n';
    return 1;
}
