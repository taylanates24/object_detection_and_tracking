#include "config_checks.h"

#include <algorithm>
#include <cstdint>
#include <variant>

namespace {

struct TypeOf {
    unsigned operator()(Null) const { return kNull; }
    unsigned operator()(bool) const { return kBool; }
    unsigned operator()(std::int64_t) const { return kWhole; }
    unsigned operator()(double) const { return kReal; }
    unsigned operator()(const std::string&) const { return kText; }
    unsigned operator()(const List&) const { return kList; }
    unsigned operator()(const Timestamp&) const { return 0; }  // no key takes it
    unsigned operator()(const Mapping&) const { return 0; }
};

bool is_key(const Value& key, std::string_view name) {
    const auto* text = std::get_if<std::string>(&key.data);
    return text != nullptr && *text == name;
}

const Rule* rule_of(const Value& key, Rules rules) {
    const auto rule = std::ranges::find_if(
        rules, [&key](const Rule& one) { return is_key(key, one.key); });
    return rule == rules.end() ? nullptr : &*rule;
}

std::string joined(const std::string& before, std::string_view word) {
    return before + (before.empty() ? "" : ", ") + std::string(word);
}

// A key in a message: a text without quotes.
std::string name_of(const Value& key) {
    const auto* text = std::get_if<std::string>(&key.data);
    return text != nullptr ? *text : repr(key);
}

}  // namespace

double number_of(const Value& value) {
    const auto* whole = std::get_if<std::int64_t>(&value.data);
    return whole != nullptr ? static_cast<double>(*whole)
                            : std::get<double>(value.data);
}

const Value* find(const Mapping& values, std::string_view key) {
    const auto entry = std::ranges::find_if(
        values, [key](const Entry& one) { return is_key(one.key, key); });
    return entry == values.end() ? nullptr : &entry->value;
}

const Mapping& check_mapping(const Value& value, std::string_view name,
                             const std::string& path) {
    const auto* mapping = std::get_if<Mapping>(&value.data);
    if (mapping == nullptr) {
        throw ConfigError(path + ": " + std::string(name) +
                          " must be a list of keys and values.");
    }
    return *mapping;
}

std::string unknown_keys(const Mapping& values, Rules rules) {
    std::string unknown;
    for (const Entry& entry : values) {
        if (rule_of(entry.key, rules) == nullptr) {
            unknown = joined(unknown, name_of(entry.key));
        }
    }
    return unknown;
}

void check_keys(const Section& section, Rules rules) {
    const std::string start = section.path + ": ";
    const std::string unknown = unknown_keys(section.values, rules);
    if (!unknown.empty()) {
        std::string known;
        for (const Rule& rule : rules) known = joined(known, rule.key);
        throw ConfigError(start + "unknown " + section.where + "key " + unknown +
                          ". The keys are " + known + ".");
    }
    for (const Rule& rule : rules) {
        if (find(section.values, rule.key) == nullptr) {
            throw ConfigError(start + section.where + "key " + std::string(rule.key) +
                              " is missing.");
        }
    }
}

void check_values(const Section& section, Rules rules) {
    for (const auto& [key, value] : section.values) {
        const Rule& rule = *rule_of(key, rules);
        const bool right_type = (std::visit(TypeOf{}, value.data) & rule.types) != 0;
        if (!right_type || !rule.allows(value)) {
            throw ConfigError(section.path + ": " + section.where + "key " +
                              std::string(rule.key) + " is " + repr(value) +
                              "; it must be " + std::string(rule.expected) + ".");
        }
    }
}
