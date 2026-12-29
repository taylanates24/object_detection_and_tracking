#include "model.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <string_view>
#include <variant>

#include "config_checks.h"
#include "yaml_value.h"

namespace {

constexpr std::string_view kSide = "a whole number of pixels, 1 or more";
constexpr int kLargest = std::numeric_limits<int>::max();

bool is_null(const Value& value) { return std::holds_alternative<Null>(value.data); }

bool is_name_list(const Value& value) {
    std::set<std::string> names;
    const List& list = std::get<List>(value.data);
    for (const Value& one : list) {
        const auto* name = std::get_if<std::string>(&one.data);
        if (name == nullptr || name->empty()) return false;
        names.insert(*name);
    }
    return !list.empty() && names.size() == list.size();
}

// The file may say one of two words.
template <const std::string_view& first, const std::string_view& second>
bool one_of(const Value& value) {
    const auto& word = std::get<std::string>(value.data);
    return word == first || word == second;
}

constexpr std::string_view kLetterbox = "letterbox";
constexpr std::string_view kStretch = "stretch";
constexpr std::string_view kCv2 = "cv2";
constexpr std::string_view kPil = "pil";
constexpr std::string_view kBgr = "bgr";
constexpr std::string_view kRgb = "rgb";

bool side(const Value& value) { return number_of(value) >= 1; }
bool pixel_value(const Value& value) {
    return is_null(value) || (number_of(value) >= 0 && number_of(value) <= 255);
}
bool divisor(const Value& value) {
    return number_of(value) > 0 && std::isfinite(number_of(value));
}
bool overlap(const Value& value) {
    return is_null(value) || (number_of(value) > 0 && number_of(value) <= 1);
}

constexpr std::array kRules{
    // every key is needed
    Rule{"classes", kList, is_name_list, "a list of different names"},
    Rule{"height", kWhole, side, kSide},
    Rule{"width", kWhole, side, kSide},
    Rule{"resize", kText, one_of<kLetterbox, kStretch>, "letterbox or stretch"},
    Rule{"resampling", kText, one_of<kCv2, kPil>, "cv2 or pil"},
    Rule{"pad_value", kWhole | kNull, pixel_value,
         "a whole number from 0 to 255, or null"},
    Rule{"channels", kText, one_of<kBgr, kRgb>, "bgr or rgb"},
    Rule{"divide_by", kNumber, divisor, "a number above 0"},
    Rule{"nms_iou", kNumber | kNull, overlap, "a number above 0, at most 1, or null"},
};

std::vector<std::string> names_of(const Value& value) {
    std::vector<std::string> names;
    for (const Value& name : std::get<List>(value.data)) {
        names.push_back(std::get<std::string>(name.data));
    }
    return names;
}

int side_of(const Section& section, std::string_view key) {
    const auto value = std::get<std::int64_t>(find(section.values, key)->data);
    if (value > kLargest) {
        throw ConfigError(section.path + ": key " + std::string(key) + " is " +
                          std::to_string(value) + "; that is too large.");
    }
    return static_cast<int>(value);
}

ModelSpec spec_of(const Section& section) {
    const auto value = [&section](std::string_view key) -> const Value& {
        return *find(section.values, key);
    };
    const auto text = [&value](std::string_view key) {
        return std::get<std::string>(value(key).data);
    };
    ModelSpec model{names_of(value("classes")),
                    side_of(section, "height"),
                    side_of(section, "width"),
                    text("resize"),
                    {},
                    text("channels"),
                    number_of(value("divide_by")),
                    {},
                    text("resampling")};
    if (!is_null(value("pad_value"))) {
        model.pad_value = static_cast<int>(number_of(value("pad_value")));
    }
    if (!is_null(value("nms_iou"))) model.nms_iou = number_of(value("nms_iou"));
    return model;
}

}  // namespace

ModelSpec read_model(const std::string& path) {
    const Value file = read_yaml(path);
    const Section section{check_mapping(file, "the file", path), "", path};
    check_keys(section, kRules);
    check_values(section, kRules);
    ModelSpec model = spec_of(section);
    if (model.pad_value.has_value() == (model.resize == kStretch)) {
        throw ConfigError(
            path +
            ": pad_value must be a number with resize: letterbox and null "
            "with resize: stretch.");
    }
    return model;
}

void check_supported(const ModelSpec& model, const std::string& path) {
    if (model.resize == kStretch && model.resampling == kPil && !model.nms_iou) return;
    throw ConfigError(
        path +
        ": the C++ program only runs models with resize: stretch, "
        "resampling: pil and nms_iou: null. Use inference.py for this one.");
}
