#include "config.h"

#include <array>
#include <cmath>
#include <string_view>
#include <variant>

#include "config_checks.h"
#include "yaml_value.h"

namespace {

constexpr std::string_view kSeconds = "a number of seconds, 0 or more";

bool anything(const Value& /*value*/) { return true; }
bool at_least_0(const Value& value) { return number_of(value) >= 0; }
bool at_least_1(const Value& value) { return number_of(value) >= 1; }
bool finite_time(const Value& value) {
    return number_of(value) >= 0 && std::isfinite(number_of(value));
}
bool overlap(const Value& value) {
    return number_of(value) > 0 && number_of(value) <= 1;
}
bool score(const Value& value) {
    return number_of(value) >= 0 && number_of(value) <= 1;
}
bool not_empty(const Value& value) {
    return !std::get<std::string>(value.data).empty();
}

bool encoder_name(const Value& value) {
    const auto& name = std::get<std::string>(value.data);
    return name == "mp4v" || name == "nvenc";
}

constexpr std::array kTrackerRules{
    // every key may be left out
    Rule{"iou_threshold", kNumber, overlap, "a number above 0, at most 1"},
    Rule{"min_hits", kWhole, at_least_1, "a whole number, 1 or more"},
    Rule{"max_age", kNumber, finite_time, kSeconds},
    Rule{"keep_lost", kNumber, finite_time, kSeconds},
    Rule{"skip_frame", kWhole, at_least_0, "a whole number of frames, 0 or more"},
};
constexpr std::array kDetectorRules{
    Rule{"model", kText, not_empty, "a path"},
    Rule{"engine", kText, not_empty, "a path"},
    Rule{"score_thr", kNumber, score, "a number from 0 to 1"},
};
constexpr std::array kFileRules{
    Rule{"tracker", 0, anything, ""},  // the sections are checked on their own
    Rule{"detector", 0, anything, ""},
    Rule{"input_video", kText, not_empty, "a path"},
    Rule{"save_video", kBool, anything, "true or false"},
    Rule{"save_video_path", kText, not_empty, "a path"},
    Rule{"save_video_encoder", kText, encoder_name, "mp4v or nvenc"},
};
constexpr std::size_t kSections = 2;

template <typename Type>
const Type& get(const Mapping& values, std::string_view key) {
    return std::get<Type>(find(values, key)->data);
}

// The names of the first tracker now count in other units.
void refuse_first_tracker(const Mapping& values, const std::string& path) {
    if (find(values, "iou_thr") == nullptr) return;
    throw ConfigError(
        path +
        ": this is a config of the first tracker. Rename iou_thr to iou_threshold "
        "(overlap, default 0.2). The units changed too: max_age is now in seconds, not "
        "frames (default 1.0), and min_hits counts the first detection (default 2). "
        "keep_lost (seconds, default 0.1) is new; skip_frame is still in frames.");
}

void check_tracker_keys(const Mapping& values, const std::string& path) {
    refuse_first_tracker(values, path);
    const std::string unknown = unknown_keys(values, kTrackerRules);
    if (unknown.empty()) return;
    throw ConfigError(
        path + ": unknown tracker key " + unknown +
        ". The keys are iou_threshold (overlap), min_hits (detections), "
        "max_age (seconds), keep_lost (seconds) and skip_frame (frames).");
}

// A key that is not given keeps its default.
Settings read_settings(const Value& section, const std::string& path) {
    const Mapping& values = check_mapping(section, "tracker", path);
    check_tracker_keys(values, path);
    check_values({values, "tracker ", path}, kTrackerRules);
    Settings settings;
    const auto set_number = [&values](std::string_view key, double& setting) {
        if (const Value* value = find(values, key)) setting = number_of(*value);
    };
    const auto set_whole = [&values](std::string_view key, std::int64_t& setting) {
        if (find(values, key) != nullptr) setting = get<std::int64_t>(values, key);
    };
    set_number("iou_threshold", settings.tracker.iou_threshold);
    set_whole("min_hits", settings.tracker.min_hits);
    set_number("max_age", settings.tracker.max_age);
    set_number("keep_lost", settings.keep_lost);
    set_whole("skip_frame", settings.skip_frame);
    return settings;
}

DetectorConfig read_detector(const Value& section, const std::string& path) {
    const Mapping& values = check_mapping(section, "detector", path);
    if (find(values, "checkpoint_path") != nullptr ||
        find(values, "config") != nullptr) {
        throw ConfigError(
            path +
            ": this is a config of the mmdetection detector. checkpoint_path and "
            "config "
            "are gone: model names the definition file of the model, such as "
            "models/yolox_x.yaml, and engine the file that export.build_engine builds "
            "from its export. score_thr stays.");
    }
    const Section named{values, "detector ", path};
    check_keys(named, kDetectorRules);
    check_values(named, kDetectorRules);
    return {get<std::string>(values, "model"), get<std::string>(values, "engine"),
            number_of(*find(values, "score_thr"))};
}

// The keys of the file, and those that may be left out with their defaults.
Mapping with_defaults(Mapping values) {
    if (find(values, "save_video_encoder") == nullptr) {
        values.push_back({{std::string("save_video_encoder")}, {std::string("mp4v")}});
    }
    return values;
}

// Checks the keys of the file itself; the messages follow the order of the rules.
void check_file(const Mapping& values, const std::string& path) {
    check_keys({values, "", path}, kFileRules);
    Mapping settings;
    for (const Rule& rule : Rules(kFileRules).subspan(kSections)) {
        settings.push_back({{std::string(rule.key)}, *find(values, rule.key)});
    }
    check_values({settings, "", path}, kFileRules);
}

}  // namespace

Config read_config(const std::string& path) {
    const Value file = read_yaml(path);
    const Mapping values = with_defaults(check_mapping(file, "the file", path));
    check_file(values, path);
    Config config{read_settings(*find(values, "tracker"), path),
                  read_detector(*find(values, "detector"), path),
                  get<std::string>(values, "input_video"),
                  {}};
    if (get<bool>(values, "save_video")) {
        config.output_video = get<std::string>(values, "save_video_path");
    }
    if (get<std::string>(values, "save_video_encoder") == "nvenc") {
        config.encoder = VideoEncoder::kNvenc;
    }
    return config;
}
