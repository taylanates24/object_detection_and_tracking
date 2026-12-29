#include "yaml_value.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string_view>
#include <system_error>
#include <utility>

#include "yaml_scalar.h"

namespace {

constexpr int kDeepest = 100;  // a file can hold a list that holds itself

// --- as Python writes a value ---

// The digits are the fewest that are read as the same number again.
std::string repr_of(double value) {
    if (std::isnan(value)) return "nan";
    if (std::isinf(value)) return value < 0 ? "-inf" : "inf";
    std::array<char, 400> buffer{};
    const double size = std::abs(value);
    const bool with_exponent = size != 0 && (size < 1e-4 || size >= 1e16);
    const auto format =
        with_exponent ? std::chars_format::scientific : std::chars_format::fixed;
    char* const end =
        std::to_chars(buffer.data(), buffer.data() + buffer.size(), value, format).ptr;
    std::string text(buffer.data(), end);
    if (!with_exponent && text.find('.') == text.npos) text += ".0";
    return text;
}

std::string repr_of(const std::string& text) {
    const bool has_single = text.find('\'') != text.npos;
    const char quote = has_single && text.find('"') == text.npos ? '"' : '\'';
    std::string quoted(1, quote);
    for (const char letter : text) {
        constexpr std::string_view kHex = "0123456789abcdef";
        const auto code = static_cast<unsigned char>(letter);
        if (letter == quote || letter == '\\') {
            quoted += {'\\', letter};
        } else if (letter == '\n') {
            quoted += "\\n";
        } else if (letter == '\r') {
            quoted += "\\r";
        } else if (letter == '\t') {
            quoted += "\\t";
        } else if (code < 0x20 || code == 0x7f) {
            quoted += {'\\', 'x', kHex[code / 16U], kHex[code % 16U]};
        } else {
            quoted += letter;
        }
    }
    return quoted + quote;
}

struct Repr {
    std::string operator()(Null) const { return "None"; }
    std::string operator()(bool value) const { return value ? "True" : "False"; }
    std::string operator()(std::int64_t value) const { return std::to_string(value); }
    std::string operator()(double value) const { return repr_of(value); }
    std::string operator()(const std::string& text) const { return repr_of(text); }
    std::string operator()(const Timestamp& time) const { return time.text; }
    std::string operator()(const List& list) const {
        std::string text;
        for (const Value& value : list) {
            text += (text.empty() ? "" : ", ") + repr(value);
        }
        return "[" + text + "]";
    }
    std::string operator()(const Mapping& mapping) const {
        std::string text;
        for (const auto& [key, value] : mapping) {
            text += (text.empty() ? "" : ", ") + repr(key) + ": " + repr(value);
        }
        return "{" + text + "}";
    }
};

// --- from the nodes of yaml-cpp ---

[[noreturn]] void refuse(const YAML::Node& node, const std::string& reason) {
    throw ConfigError("line " + std::to_string(node.Mark().line + 1) + ": " + reason);
}

// Makes the values of one file. yaml-cpp tags a text without quotes "?", and one with
// quotes or in a block "!".
class Reader {
public:
    explicit Reader(const std::string& source) : source_(source) {}

    Value value_of(const YAML::Node& node, int depth = 0) const {
        if (depth > kDeepest) refuse(node, "the lists are nested too deeply.");
        if (node.IsNull()) return {Null{}};
        if (node.Tag() != "?" && node.Tag() != "!") {
            refuse(node, "the tag " + node.Tag() + " is not supported.");
        }
        if (node.IsScalar()) return scalar_of(node);
        if (node.IsMap()) return {mapping_of(node, depth + 1)};
        List list;
        for (const YAML::Node& element : node) {
            list.push_back(value_of(element, depth + 1));
        }
        return {std::move(list)};
    }

private:
    Value scalar_of(const YAML::Node& node) const {
        const std::string& text = node.Scalar();
        if (node.Tag() == "!") {
            check_quotes(node);
            return {text};
        }
        // PyYAML merges the keys of `<<` and has no value for `=`
        if (text == "<<" || text == "=") refuse(node, text + " needs quotes.");
        try {
            return plain_scalar(text);
        } catch (const std::invalid_argument& error) {
            refuse(node, text + ": " + error.what() + ".");
        }
    }

    // yaml-cpp takes the end of the file for a quote that is missing.
    void check_quotes(const YAML::Node& node) const {
        const auto start = static_cast<std::size_t>(node.Mark().pos);
        if (start >= source_.size()) return;
        const char quote = source_[start];
        if (quote == '!') refuse(node, "the tag ! is not supported.");
        if (quote != '\'' && quote != '"') return;
        for (std::size_t i = start + 1; i < source_.size(); ++i) {
            if (source_[i] == '\\' && quote == '"') {
                ++i;
            } else if (source_[i] == quote) {
                // two single quotes in a row are one in the text
                if (quote == '"' || !source_.substr(i).starts_with("''")) return;
                ++i;
            }
        }
        refuse(node, "a quote is not closed.");
    }

    // A key that is given twice has its last value, at the place of the first.
    Mapping mapping_of(const YAML::Node& node, int depth) const {
        Mapping mapping;
        for (const auto& pair : node) {
            if (pair.first.IsSequence() || pair.first.IsMap()) {
                refuse(pair.first, "a key must be a single text.");
            }
            Entry entry{value_of(pair.first, depth), value_of(pair.second, depth)};
            const auto before =
                std::ranges::find(mapping, repr(entry.key),
                                  [](const Entry& one) { return repr(one.key); });
            if (before == mapping.end()) {
                mapping.push_back(std::move(entry));
            } else {
                before->value = std::move(entry.value);
            }
        }
        return mapping;
    }

    const std::string& source_;
};

// Whether every tab of the line is in quotes or in a comment.
bool has_only_quoted_tabs(std::string_view line) {
    char quote = '\0';  // the one that is open
    char before = ' ';
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char letter = line[i];
        if (quote != '\0') {
            if (letter == '\\' && quote == '"') {
                ++i;
            } else if (letter == quote) {
                quote = '\0';
            }
        } else if (letter == '\t') {
            return false;
        } else if (letter == '#' && before == ' ') {
            return true;
        } else if ((letter == '"' || letter == '\'') &&
                   std::string_view(" ,:[{'").find(before) != std::string_view::npos) {
            quote =
                letter;  // also the second one of two in a row, which opens it again
        }
        before = letter;
    }
    return true;
}

// PyYAML takes a tab only in quotes, in a comment and in a block; yaml-cpp also takes
// it for a space.
void check_tabs(const std::string& source) {
    std::istringstream lines(source);
    std::string line;
    for (int number = 1; std::getline(lines, line); ++number) {
        if (!has_only_quoted_tabs(line)) {
            throw ConfigError("line " + std::to_string(number) +
                              ": a tab is not allowed here; use spaces.");
        }
    }
}

std::string text_of_file(const std::string& path) {
    const auto stop = [] { throw ConfigError(std::generic_category().message(errno)); };
    const std::ifstream file(path, std::ios::binary);
    if (!file) stop();
    std::ostringstream text;
    errno = 0;  // an empty file fails too, without an error
    if (!(text << file.rdbuf()) && errno != 0) stop();
    return text.str();
}

// Without the mark that some editors put before UTF-8; yaml-cpp does not count it.
std::string without_mark(std::string text) {
    if (text.starts_with("\xef\xbb\xbf")) text.erase(0, 3);
    return text;
}

Value only_document(const std::string& text) {
    check_tabs(text);
    const std::vector<YAML::Node> documents = YAML::LoadAll(text);
    if (documents.size() > 1) throw ConfigError("the file has more than one document.");
    return documents.empty() ? Value{} : Reader(text).value_of(documents.front());
}

}  // namespace

std::string repr(const Value& value) { return std::visit(Repr{}, value.data); }

Value read_yaml(const std::string& path) {
    try {
        return only_document(without_mark(text_of_file(path)));
    } catch (const ConfigError& error) {
        throw ConfigError(path + ": " + error.what());
    } catch (const YAML::Exception& error) {
        throw ConfigError(path + ": " + error.what());
    }
}
