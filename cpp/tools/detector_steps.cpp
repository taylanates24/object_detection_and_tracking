// Runs a `Detector` on a GPU that is not there and prints what it orders, for the
// tests.
//
//   detector_steps one_piece fails
//
// `fails` is nothing, capture or wait: every capture, or the first wait. The commands
// on the standard input are
//
//   start height width shade   begin on a picture whose pixels are all `shade`
//   detect number              print the box of the picture that was started as
//   `number` wait
//
// Every step of the work is a line; a command ends with `ok` or `error ...`.

#include <algorithm>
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

// Finds one object, as many pixels further right as the picture is bright. A run writes
// over the outputs of the one before, as on a GPU.
class NoGpu : public GpuWork {
public:
    explicit NoGpu(std::string fails) : fails_(std::move(fails)) {}
    ~NoGpu() override { say("destroy"); }

    Size input_size() const override { return {32, 64}; }
    std::size_t classes() const override { return 1; }
    void stage(const Picture& picture) override {
        say("stage");
        shade_ = picture.pixels.front();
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
    RawOutputs fetch() override { return {{left_, 4, left_ + 32, 28}, {0.9F}}; }

private:
    void run() { left_ = 8 + shade_; }

    std::string fails_;
    float shade_ = 0;
    float left_ = 0;
};

void run_command(const std::string& command, Detector& detector,
                 std::vector<Started>& started) {
    if (command == "start") {
        const Size size{read<int>(std::cin), read<int>(std::cin)};
        const auto shade = static_cast<std::uint8_t>(read<int>(std::cin));
        std::vector<std::uint8_t> pixels(
            static_cast<std::size_t>(std::max(size.height * size.width * 3, 0)), shade);
        started.push_back(detector.start({pixels, size}));
        std::ranges::fill(pixels, std::uint8_t{200});  // the picture is drawn on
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
    if (arguments.size() != 3) {
        std::cerr << "usage: detector_steps one_piece fails\n";
        return 2;
    }
    Detector detector(std::make_unique<NoGpu>(arguments[2]), 0.4,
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
