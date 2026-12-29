#include "yaml_scalar.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <regex>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

constexpr std::array kTrue{"yes",  "Yes", "YES", "true", "True",
                           "TRUE", "on",  "On",  "ON"};
constexpr std::array kFalse{"no",    "No",  "NO",  "false", "False",
                            "FALSE", "off", "Off", "OFF"};
constexpr std::array kNull{"", "~", "null", "Null", "NULL"};
constexpr std::size_t kLongest = 1000;  // characters of a number or a time

// Whether the whole text has the form of an integer: binary, octal, decimal,
// hexadecimal or, with colons, to the base of 60.
bool is_integer(const std::string& text) {
    static const std::regex form(
        "[-+]?(0b[01_]+|0[0-7_]+|0|[1-9][0-9_]*|0x[0-9a-fA-F_]+"
        "|[1-9][0-9_]*(:[0-5]?[0-9])+)");
    return std::regex_match(text, form);
}

// The same for a number with a point. An exponent needs a point before it and a sign,
// and a number that starts with the point has no sign.
bool is_float(const std::string& text) {
    static const std::regex form(R"([-+]?[0-9][0-9_]*\.[0-9_]*([eE][-+][0-9]+)?)"
                                 R"(|\.[0-9][0-9_]*([eE][-+][0-9]+)?)"
                                 R"(|[-+]?[0-9][0-9_]*(:[0-5]?[0-9])+\.[0-9_]*)"
                                 R"(|[-+]?\.(inf|Inf|INF)|\.(nan|NaN|NAN))");
    return std::regex_match(text, form);
}

bool is_timestamp(const std::string& text) {
    static const std::regex form(R"([0-9]{4}-[0-9]{2}-[0-9]{2})"
                                 R"(|[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}([Tt]|[ \t]+))"
                                 R"([0-9]{1,2}:[0-9]{2}:[0-9]{2}(\.[0-9]*)?)"
                                 R"(([ \t]*(Z|[-+][0-9]{1,2}(:[0-9]{2})?))?)");
    return std::regex_match(text, form);
}

// Takes the sign off the front of the text and says whether it is a minus.
bool take_minus(std::string_view& text) {
    const bool minus = text.starts_with('-');
    if (minus || text.starts_with('+')) text.remove_prefix(1);
    return minus;
}

// The parts of the text between its colons.
std::vector<std::string_view> parts_of(std::string_view text) {
    std::vector<std::string_view> parts;
    for (auto colon = text.find(':'); colon != text.npos; colon = text.find(':')) {
        parts.push_back(text.substr(0, colon));
        text.remove_prefix(colon + 1);
    }
    parts.push_back(text);
    return parts;
}

std::int64_t digits(std::string_view text, int base) {
    std::int64_t value = 0;
    const char* end = text.data() + text.size();
    const auto [stopped, error] = std::from_chars(text.data(), end, value, base);
    if (error == std::errc::result_out_of_range) {
        throw std::invalid_argument("the number is too large");
    }
    if (error != std::errc{} || stopped != end) {
        throw std::invalid_argument("the number has no digits");
    }
    return value;
}

std::int64_t to_base_60(std::string_view text) {
    std::int64_t value = 0;
    for (const std::string_view part : parts_of(text)) {
        if (__builtin_mul_overflow(value, 60, &value) ||
            __builtin_add_overflow(value, digits(part, 10), &value)) {
            throw std::invalid_argument("the number is too large");
        }
    }
    return value;
}

std::int64_t size_of_integer(std::string_view text) {
    if (text.starts_with("0b")) return digits(text.substr(2), 2);
    if (text.starts_with("0x")) return digits(text.substr(2), 16);
    if (text.starts_with('0')) return digits(text, 8);
    if (text.find(':') != text.npos) return to_base_60(text);
    return digits(text, 10);
}

double size_of_float(std::string_view text) {
    if (text == ".inf") return std::numeric_limits<double>::infinity();
    if (text == ".nan") return std::numeric_limits<double>::quiet_NaN();
    double value = 0;
    double base = 1;
    auto parts = parts_of(text);
    std::ranges::reverse(parts);
    for (const std::string_view part : parts) {
        // not from_chars, which gives no value for one that is too large or too small
        value += std::strtod(std::string(part).c_str(), nullptr) * base;
        base *= 60;
    }
    return value;
}

template <typename Number>
Number with_sign(std::string_view text, Number (*size_of)(std::string_view)) {
    const bool minus = take_minus(text);
    const Number size = size_of(text);
    return minus ? -size : size;
}

}  // namespace

Value plain_scalar(const std::string& text) {
    const auto is_text = [&text](const char* word) { return text == word; };
    if (std::ranges::any_of(kNull, is_text)) return {Null{}};
    if (std::ranges::any_of(kTrue, is_text)) return {true};
    if (std::ranges::any_of(kFalse, is_text)) return {false};
    if (text.size() > kLongest) return {text};

    std::string number;  // without what only separates its digits
    for (const char letter : text) {
        if (letter == '_') continue;
        number += static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
    }
    if (is_float(text)) return {with_sign(number, size_of_float)};
    if (is_integer(text)) return {with_sign(number, size_of_integer)};
    if (is_timestamp(text)) return {Timestamp{text}};
    return {text};
}
