// The values of a YAML file, as PyYAML gives them to the Python program.
//
// yaml-cpp only splits a file into texts. What a text without quotes means is decided
// here, by the types of YAML 1.1 (https://yaml.org/type/) as `yaml.safe_load` reads
// them: `yes` is true, `010` is 8, `1:30` is 90 and `1e-3` is a text.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

// What is wrong with a file, in words for the user.
class ConfigError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct Value;
struct Entry;
using Null = std::monostate;
using List = std::vector<Value>;
using Mapping = std::vector<Entry>;  // in the order of the file, every key once

struct Timestamp {  // no setting is one, so its parts are not read
    std::string text;
};

struct Value {
    std::variant<Null, bool, std::int64_t, double, std::string, Timestamp, List,
                 Mapping>
        data;
};

struct Entry {
    Value key;
    Value value;
};

// The value as Python writes it in a message: `repr`.
std::string repr(const Value& value);

// The value of a YAML file. It stops with a ConfigError that names the file, also at
// three things that PyYAML reads: tags (`!!str`), merge keys (`<<`) and whole numbers
// of more than 63 bits.
Value read_yaml(const std::string& path);
