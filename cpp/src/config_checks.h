// Checks of the keys and values of a YAML file; each stops with a ConfigError that has
// the words of config_checks.py.
#pragma once

#include <span>
#include <string>
#include <string_view>

#include "yaml_value.h"

// The types that a key takes, to be joined with |.
inline constexpr unsigned kNull = 1;
inline constexpr unsigned kBool = 2;
inline constexpr unsigned kWhole = 4;
inline constexpr unsigned kReal = 8;
inline constexpr unsigned kText = 16;
inline constexpr unsigned kList = 32;
inline constexpr unsigned kNumber = kWhole | kReal;

struct Rule {
    std::string_view key;
    unsigned types;
    bool (*allows)(const Value&);  // called for a value of one of the types
    std::string_view expected;     // the range in words
};
using Rules = std::span<const Rule>;

// Keys and values, and what the messages call them.
struct Section {
    const Mapping& values;
    std::string where;  // before the word key: "tracker " or nothing
    std::string path;   // of the file
};

// An integer or a number with a point, as a number.
double number_of(const Value& value);

// The value of a key, or a null pointer if it is not there.
const Value* find(const Mapping& values, std::string_view key);

// Stops unless the value holds keys and values; `name` is what it is called.
const Mapping& check_mapping(const Value& value, std::string_view name,
                             const std::string& path);

// The keys that have no rule, joined with commas.
std::string unknown_keys(const Mapping& values, Rules rules);

// Stops unless the keys are exactly those of the rules.
void check_keys(const Section& section, Rules rules);

// Stops at a value of the wrong type or outside its range. Every key needs a rule.
void check_values(const Section& section, Rules rules);
