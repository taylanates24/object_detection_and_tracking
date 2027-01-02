// Runs a `Detector` on a GPU that is not there and prints what it orders, for the
// tests.
//
//   detector_steps one_piece fails [batch]
//
// `fails` is nothing, capture or wait: every capture, or the first wait. A run takes
// `batch` pictures, 1 if not said. The commands on the standard input are
//
//   start height width shade   begin on a picture whose pixels are all `shade`
//   group height width count shade...   begin on `count` such pictures in one run
//   mixed                      begin on two pictures of two sizes in one run
//   detect number              print the box of the picture that was started as
//                              `number`, counted from 0
//   wait
//
// Every step of the work is a line; a command ends with `ok` or `error ...`.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "detector.h"
#include "numbers.h"

namespace {

void say(const std::string& step) { std::cout << step << '\n'; }

// Finds one object in a picture, as many pixels further right as the picture is bright.
// A run writes over the outputs of the one before, as on a GPU, and a place without a
// picture keeps the one that was there.
class NoGpu : public GpuWork {
public:
    NoGpu(std::string fails, std::size_t places)
        : fails_(std::move(fails)), shades_(places), left_(places) {}
    ~NoGpu() override { say("destroy"); }

    Size input_size() const override { return {32, 64}; }
    std::size_t classes() const override { return 1; }
    std::size_t batch() const override { return shades_.size(); }
    void stage(std::span<const Picture> pictures) override {
        say(batch() == 1 ? "stage" : "stage " + std::to_string(pictures.size()));
        for (std::size_t place = 0; place < pictures.size(); ++place) {
            shades_.at(place) = pictures[place].pixels.front();
        }
    }
    void queue() override {
        say("queue");
        run();
    }
    void capture() override {
        say("capture");
        if (fails_ == "capture") throw std::runtime_error("no graph today");
    }
    void launch() override {
        say("launch");
        run();
    }
    void forget() override { say("forget"); }
    void wait() override {
        say("wait");
        if (fails_ != "wait") return;
        fails_.clear();
        throw std::runtime_error("the run failed");
    }
    std::vector<RawOutputs> fetch(std::size_t pictures) override {
        std::vector<RawOutputs> outputs;
        for (std::size_t place = 0; place < pictures; ++place) {
            const float left = left_.at(place);
            outputs.push_back({{left, 4, left + 32, 28}, {0.9F}});
        }
        return outputs;
    }

private:
    void run() {
        for (std::size_t place = 0; place < batch(); ++place) {
            left_[place] = 8 + shades_[place];
        }
    }

    std::string fails_;
    std::vector<float> shades_;
    std::vector<float> left_;
};

// A picture whose pixels are all `shade`.
struct Shaded {
    Shaded(const Size& of, int shade)
        : size(of),
          pixels(static_cast<std::size_t>(std::max(of.height * of.width * 3, 0)),
                 static_cast<std::uint8_t>(shade)) {}

    Size size;
    std::vector<std::uint8_t> pixels;
};

// Starts the detector on the pictures in one run and draws on them afterwards.
void start_on(std::vector<Shaded>& shaded, Detector& detector,
              std::vector<Started>& started) {
    std::vector<Picture> pictures;
    pictures.reserve(shaded.size());
    for (const Shaded& one : shaded) pictures.push_back({one.pixels, one.size});
    for (Started& one : detector.start(pictures)) started.push_back(std::move(one));
    for (Shaded& one : shaded) std::ranges::fill(one.pixels, std::uint8_t{200});
}

void run_command(const std::string& command, Detector& detector,
                 std::vector<Started>& started) {
    if (command == "start" || command == "group") {
        const Size size{read<int>(std::cin), read<int>(std::cin)};
        const int count = command == "start" ? 1 : read<int>(std::cin);
        std::vector<Shaded> shaded;
        shaded.reserve(static_cast<std::size_t>(count));
        for (int place = 0; place < count; ++place) {
            shaded.emplace_back(size, read<int>(std::cin));
        }
        start_on(shaded, detector, started);
    } else if (command == "mixed") {
        std::vector<Shaded> shaded{{{32, 64}, 0}, {{64, 64}, 0}};
        start_on(shaded, detector, started);
    } else if (command == "detect") {
        for (const Detection& found :
             started.at(read<std::size_t>(std::cin)).detect()) {
            std::cout << "box";
            for (const double side : found.box) std::cout << ' ' << text_of(side);
            std::cout << '\n';
        }
    } else if (command == "wait") {
        detector.wait();
    } else {
        throw std::invalid_argument("no command: " + command);
    }
}

}  // namespace

int main(int count, char** words) try {
    const std::span<char*> arguments(words, static_cast<std::size_t>(count));
    if (arguments.size() != 3 && arguments.size() != 4) {
        std::cerr << "usage: detector_steps one_piece fails [batch]\n";
        return 2;
    }
    const auto batch =
        arguments.size() == 4 ? parse<std::size_t>(arguments[3]) : std::size_t{1};
    Detector detector(std::make_unique<NoGpu>(arguments[2], batch), 0.4,
                      parse<int>(arguments[1]) != 0);
    std::vector<Started> started;
    for (std::string command; std::cin >> command;) {
        try {
            run_command(command, detector, started);
            say(detector.in_one_piece() ? "ok one piece" : "ok");
        } catch (const std::exception& error) {
            say(std::string("error ") + error.what());
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "detector_steps: " << error.what() << '\n';
    return 1;
}
