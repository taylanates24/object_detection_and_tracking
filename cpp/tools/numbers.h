// Numbers as text that Python and C++ read and write without a loss.
#pragma once

#include <array>
#include <charconv>
#include <istream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

template <typename Number>
Number parse(std::string_view text) {
    Number value{};
    const char* end = text.data() + text.size();
    const auto [stopped, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || stopped != end) {
        throw std::invalid_argument("not a number: '" + std::string(text) + "'");
    }
    return value;
}

template <typename Number>
Number read(std::istream& input) {
    std::string word;
    if (!(input >> word)) throw std::runtime_error("the input ends too early");
    return parse<Number>(word);
}

// The shortest text that is read as the same number again.
inline std::string text_of(double value) {
    std::array<char, 32> buffer{};
    const auto [end, error] =
        std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
    if (error != std::errc{}) throw std::runtime_error("a number is too long");
    return {buffer.data(), end};
}
