// The program with a GPU that is not there, for the tests.
//
//   fake_program fails call [--batch pictures] --infer_cfg config.yaml
//
// The standard input holds what the model gives, picture after picture: the number of
// boxes as a 32 bit integer, the boxes and their scores as raw floats. A run takes a
// batch of pictures, 1 if not said. At the run with the number `call`, `fails` says
// what happens: nothing, the queueing or the wait fails, or Ctrl+C is pressed.

#include <csignal>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "arrays.h"
#include "model.h"
#include "numbers.h"
#include "program.h"

namespace {

struct Plan {
    std::string fails;
    int call;
    std::size_t batch = 1;
};

class NoGpu : public GpuWork {
public:
    NoGpu(const ModelSpec& model, std::vector<RawOutputs> outputs, Plan plan)
        : input_{model.height, model.width},
          classes_(model.classes.size()),
          outputs_(std::move(outputs)),
          plan_(std::move(plan)) {}

    Size input_size() const override { return input_; }
    std::size_t classes() const override { return classes_; }
    std::size_t batch() const override { return plan_.batch; }
    void stage(std::span<const Picture> /*pictures*/) override {}
    void queue() override { run(); }
    void capture() override {}
    void launch() override { run(); }
    void forget() override {}
    void wait() override {
        if (happens("wait")) throw std::runtime_error("the model failed");
    }
    std::vector<RawOutputs> fetch(std::size_t pictures) override {
        std::vector<RawOutputs> found;
        while (found.size() < pictures) found.push_back(outputs_.at(next_++));
        return found;
    }

private:
    bool happens(const std::string& what) const {
        return plan_.fails == what && runs_ - 1 == plan_.call;
    }
    void run() {
        ++runs_;
        if (happens("queue")) throw std::runtime_error("the model failed");
        if (happens("interrupt")) static_cast<void>(std::raise(SIGINT));
    }

    Size input_;
    std::size_t classes_;
    std::vector<RawOutputs> outputs_;
    Plan plan_;
    std::size_t next_ = 0;  // the outputs of the next picture
    int runs_ = 0;
};

std::vector<RawOutputs> read_outputs(std::size_t classes) {
    std::vector<RawOutputs> outputs;
    while (std::cin.peek() != std::char_traits<char>::eof()) {
        const auto boxes =
            static_cast<std::size_t>(read_array<std::int32_t>(1).front());
        auto sides = read_array<float>(boxes * 4);
        outputs.push_back({std::move(sides), read_array<float>(boxes * classes)});
    }
    return outputs;
}

}  // namespace

int main(int count, char** words) try {
    const std::span<char*> arguments(words, static_cast<std::size_t>(count));
    if (arguments.size() < 3) {
        std::cerr << "usage: fake_program fails call [--batch pictures] "
                     "[--infer_cfg config]\n";
        return 2;
    }
    Plan plan{arguments[1], parse<int>(arguments[2])};
    std::size_t taken = 3;
    if (arguments.size() > 4 && std::string_view(arguments[3]) == "--batch") {
        plan.batch = parse<std::size_t>(arguments[4]);
        taken = 5;
    }
    std::vector<char*> rest{arguments[0]};
    rest.insert(rest.end(), arguments.begin() + static_cast<std::ptrdiff_t>(taken),
                arguments.end());
    return run_command_line(rest, [&plan](const DetectorConfig& config) {
        const ModelSpec model = read_model(config.model);
        check_supported(model, config.model);
        LoadedDetector loaded{nullptr, model.classes};
        loaded.detector = std::make_unique<Detector>(
            std::make_unique<NoGpu>(model, read_outputs(model.classes.size()), plan),
            config.score_threshold);
        return loaded;
    });
} catch (const std::exception& error) {
    std::cerr << "fake_program: " << error.what() << '\n';
    return 1;
}
