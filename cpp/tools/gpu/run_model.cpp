// Runs an engine on pictures and writes what the model takes and gives, for the tests.
//
//   run_model model engine one_piece ahead pictures
//
// Every picture on the standard input is its height and width, as 32 bit integers, and
// its pixels. The output for each is whether it was run in one piece, as a 32 bit
// integer, then the input of the model, the boxes and the scores as raw floats. With
// `ahead` all pictures are started before the outputs of the first are asked for, and
// the inputs, which are gone by then, are left out.

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <vector>

#include "arrays.h"
#include "config.h"
#include "detector.h"
#include "gpu/cuda_work.h"
#include "numbers.h"

namespace {

Started start_next(Detector& detector) {
    const auto sides = read_array<std::int32_t>(2);
    const auto bytes =
        static_cast<std::size_t>(sides[0]) * static_cast<std::size_t>(sides[1]) * 3;
    const auto pixels = read_array<std::uint8_t>(bytes);
    return detector.start({pixels, {sides[0], sides[1]}});
}

void write(const RawOutputs& outputs) {
    write_array(outputs.boxes);
    write_array(outputs.scores);
}

struct Options {
    bool ahead;
    int pictures;
};

void run(Detector& detector, const CudaWork& work, const Options& options) {
    std::vector<Started> started;
    std::vector<std::int32_t> in_one_piece;
    for (int number = 0; number < options.pictures; ++number) {
        started.push_back(start_next(detector));
        in_one_piece.push_back(detector.in_one_piece() ? 1 : 0);
        if (options.ahead) continue;
        const RawOutputs& outputs = started.back().outputs();
        write_array(std::vector{in_one_piece.back()});
        write_array(work.input());
        write(outputs);
    }
    for (std::size_t number = 0; options.ahead && number < started.size(); ++number) {
        write_array(std::vector{in_one_piece[number]});
        write(started[number].outputs());
    }
}

}  // namespace

int main(int count, char** words) try {
    const std::span<char*> arguments(words, static_cast<std::size_t>(count));
    if (arguments.size() != 6) {
        std::cerr << "usage: run_model model engine one_piece ahead pictures\n";
        return 2;
    }
    auto work =
        std::make_unique<CudaWork>(DetectorConfig{arguments[1], arguments[2], 0});
    const CudaWork& on_gpu = *work;
    Detector detector(std::move(work), 0, parse<int>(arguments[3]) != 0);
    run(detector, on_gpu, {parse<int>(arguments[4]) != 0, parse<int>(arguments[5])});
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
