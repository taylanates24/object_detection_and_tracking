// Runs an engine on pictures and writes what the model takes and gives, for the tests.
//
//   run_model model engine one_piece ahead pictures
//
// Every picture on the standard input is its height and width, as 32 bit integers, and
// its pixels. Pictures of one size that follow each other are run together, as many as
// a run of the engine takes. The output for each picture is whether its run was one
// piece, as a 32 bit integer, then its input of the model, its boxes and its scores as
// raw floats. With `ahead` all pictures are started before the outputs of the first are
// asked for, and the inputs, which are gone by then, are left out.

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

struct Read {
    std::vector<std::uint8_t> pixels;
    Size size;
};

std::vector<Read> read_pictures(int count) {
    std::vector<Read> pictures;
    for (int number = 0; number < count; ++number) {
        const auto sides = read_array<std::int32_t>(2);
        const auto bytes =
            static_cast<std::size_t>(sides[0]) * static_cast<std::size_t>(sides[1]) * 3;
        pictures.push_back({read_array<std::uint8_t>(bytes), {sides[0], sides[1]}});
    }
    return pictures;
}

// The pictures from `first` on that the next run takes.
std::vector<Picture> next_run(const std::vector<Read>& pictures, std::size_t first,
                              std::size_t batch) {
    std::vector<Picture> run;
    for (std::size_t at = first; at < pictures.size() && run.size() < batch; ++at) {
        const Size& size = pictures[at].size;
        if (size.height != pictures[first].size.height ||
            size.width != pictures[first].size.width) {
            break;
        }
        run.push_back({pictures[at].pixels, size});
    }
    return run;
}

void write(const RawOutputs& outputs) {
    write_array(outputs.boxes);
    write_array(outputs.scores);
}

// The input of the picture at `place` of the run that was waited for last.
void write_input(const CudaWork& work, std::size_t place) {
    const std::vector<float> all = work.input();
    const std::size_t each = all.size() / work.batch();
    const auto from = all.begin() + static_cast<std::ptrdiff_t>(place * each);
    write_array(std::vector<float>(from, from + static_cast<std::ptrdiff_t>(each)));
}

struct Options {
    bool ahead;
    int pictures;
};

void run(Detector& detector, const CudaWork& work, const Options& options) {
    const std::vector<Read> pictures = read_pictures(options.pictures);
    std::vector<Started> started;
    std::vector<std::int32_t> in_one_piece;
    while (started.size() < pictures.size()) {
        const auto group = next_run(pictures, started.size(), detector.batch());
        std::vector<Started> these = detector.start(group);
        for (std::size_t place = 0; place < these.size(); ++place) {
            in_one_piece.push_back(detector.in_one_piece() ? 1 : 0);
            started.push_back(these[place]);
            if (options.ahead) continue;
            const RawOutputs& outputs = started.back().outputs();
            write_array(std::vector{in_one_piece.back()});
            write_input(work, place);
            write(outputs);
        }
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
