// Arrays as raw bytes on the standard input and output, as NumPy keeps them.
#pragma once

#include <cstddef>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

template <typename Value>
std::vector<Value> read_array(std::size_t count) {
    std::vector<Value> values(count);
    const auto bytes = std::as_writable_bytes(std::span(values));
    // the standard streams only take char
    std::cin.read(reinterpret_cast<char*>(bytes.data()), std::ssize(bytes));
    if (std::cin.gcount() != std::ssize(bytes)) {
        throw std::runtime_error("the input ends too early");
    }
    return values;
}

template <typename Value>
void write_array(const std::vector<Value>& values) {
    const auto bytes = std::as_bytes(std::span(values));
    std::cout.write(reinterpret_cast<const char*>(bytes.data()), std::ssize(bytes));
}
