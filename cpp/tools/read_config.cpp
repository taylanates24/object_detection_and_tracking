// Reads a YAML file and prints it as a Python value, for the tests.
//
//   read_config yaml|config|model|supported path
//
// `yaml` prints the file as it is read, `config` what the config file of the program
// means and `model` what the definition file of a model means; `supported` also stops
// if this program cannot run the model. `detects_on` is that of the first frames.

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <string>

#include "config.h"
#include "model.h"
#include "yaml_value.h"

namespace {

template <typename Type>
Entry entry(const std::string& key, const Type& value) {
    return {{key}, {value}};
}

template <typename Type>
Entry entry(const std::string& key, const std::optional<Type>& value) {
    return value ? entry(key, *value) : entry(key, Null{});
}

Value config_value(const std::string& path) {
    const auto [tracking, detector, input_video, output_video, encoder] =
        read_config(path);
    List detects_on(7);
    for (std::size_t number = 0; number < detects_on.size(); ++number) {
        detects_on[number].data = tracking.detects_on(static_cast<int>(number));
    }
    return {Mapping{
        entry("iou_threshold", tracking.tracker.iou_threshold),
        entry("min_hits", tracking.tracker.min_hits),
        entry("max_age", tracking.tracker.max_age),
        entry("keep_lost", tracking.keep_lost),
        entry("skip_frame", tracking.skip_frame),
        entry("detects_on", detects_on),
        entry("model", detector.model),
        entry("engine", detector.engine),
        entry("score_thr", detector.score_threshold),
        entry("input_video", input_video),
        entry("output_video", output_video),
        entry("encoder",
              std::string(encoder == VideoEncoder::kNvenc ? "nvenc" : "mp4v")),
    }};
}

Value model_value(const std::string& path) {
    const ModelSpec model = read_model(path);
    List classes;
    for (const std::string& name : model.classes) classes.push_back({name});
    const std::optional<std::int64_t> pad_value = model.pad_value;
    return {Mapping{
        entry("classes", classes),
        entry("height", std::int64_t{model.height}),
        entry("width", std::int64_t{model.width}),
        entry("resize", model.resize),
        entry("pad_value", pad_value),
        entry("channels", model.channels),
        entry("divide_by", model.divide_by),
        entry("nms_iou", model.nms_iou),
        entry("resampling", model.resampling),
    }};
}

Value supported_value(const std::string& path) {
    check_supported(read_model(path), path);
    return model_value(path);
}

const std::map<std::string, std::function<Value(const std::string&)>> kReaders{
    {"yaml", read_yaml},
    {"config", config_value},
    {"model", model_value},
    {"supported", supported_value},
};

}  // namespace

int main(int count, char** words) try {
    const std::span<char*> arguments(words, static_cast<std::size_t>(count));
    if (arguments.size() != 3 || !kReaders.contains(arguments[1])) {
        std::cerr << "usage: read_config yaml|config|model|supported path\n";
        return 2;
    }
    std::cout << repr(kReaders.at(arguments[1])(arguments[2])) << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
