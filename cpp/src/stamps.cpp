#include "stamps.h"

#include <format>
#include <string_view>

namespace {

// In the order of `Stage`.
constexpr std::array<std::string_view, static_cast<std::size_t>(Stage::kCount)> kNames{
    "load",    "decode",  "read",  "preprocess", "submit", "wait", "postprocess",
    "tracker", "drawing", "write", "encode",     "close",  "due",  "pace"};

double seconds(Stamps::Clock::time_point at) {
    return std::chrono::duration<double>(at.time_since_epoch()).count();
}

std::string span(Stamps::Clock::time_point start, Stamps::Clock::time_point end) {
    return std::format("[{:.9f}, {:.9f}]", seconds(start), seconds(end));
}

// Writes the items as a JSON array, each as `text` gives it.
template <typename Items, typename Text>
void write_array(std::ostream& out, const Items& items, Text text) {
    out << '[';
    std::string_view between;
    for (const auto& item : items) {
        out << between << text(item);
        between = ", ";
    }
    out << ']';
}

}  // namespace

void Stamps::write(std::ostream& out, Clock::time_point start,
                   Clock::time_point end) const {
    out << R"({"run": )" << span(start, end) << R"(, "stamps": {)";
    std::string_view between;
    for (std::size_t stage = 0; stage < spans_.size(); ++stage) {
        if (spans_.at(stage).empty()) continue;  // as Python, which has no such key
        out << between << '"' << kNames.at(stage) << R"(": )";
        write_array(out, spans_.at(stage),
                    [](const Span& one) { return span(one.first, one.second); });
        between = ", ";
    }
    out << R"(}, "tracks": )";
    write_array(out, tracks_, [](std::size_t count) { return std::to_string(count); });
    out << R"(, "batches": )";
    write_array(out, batches_, [](std::size_t count) { return std::to_string(count); });
    out << R"(, "graphed": )";
    write_array(out, graphed_, [](bool one) { return one ? "true" : "false"; });
    // the work of the GPU is not split, and no packages are imported
    out << R"(, "split": [], "import_s": 0})" << '\n';
}
