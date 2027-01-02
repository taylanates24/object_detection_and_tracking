// Runs the public tracker of cpp/tracker for the tests, one frame after the other.
//
//   track_api fps [iou_threshold min_hits max_age keep_lost]
//
// Without the options, the tracker has those that the library sets itself.
//
// A frame on the standard input is `dt count` and one line for every detection,
// `x1 y1 x2 y2 label score`. A count of -1 says that the detector did not run, and a
// dt of `-` that the frame takes its usual time. The answer is `count dropped`, the
// tracks to show and the detections dropped so far, and one line for every track,
// `id x1 y1 x2 y2 label score lost`.

#include <motkit/tracker.h>

#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "numbers.h"

namespace {

std::vector<motkit::Detection> read_detections(std::int64_t count) {
    std::vector<motkit::Detection> found;
    for (std::int64_t row = 0; row < count; ++row) {
        motkit::Detection detection{};
        for (double& side : detection.box) side = read<double>(std::cin);
        detection.label = read<std::int64_t>(std::cin);
        detection.score = read<double>(std::cin);
        found.push_back(detection);
    }
    return found;
}

// `update` or `skip`, with or without the time of the frame.
std::vector<motkit::Track> advance(motkit::Tracker& tracker, std::optional<double> dt,
                                   std::int64_t count) {
    if (count < 0) return dt ? tracker.skip(*dt) : tracker.skip();
    const std::vector<motkit::Detection> found = read_detections(count);
    return dt ? tracker.update(found, *dt) : tracker.update(found);
}

void write(const motkit::Track& track) {
    std::cout << track.id;
    for (const double side : track.box) std::cout << ' ' << text_of(side);
    std::cout << ' ' << track.label << ' ' << text_of(track.score) << ' ' << track.lost
              << '\n';
}

void run(motkit::Tracker tracker) {
    while (std::cin >> std::ws, !std::cin.eof()) {
        std::string time;
        std::cin >> time;
        const std::optional<double> dt =
            time == "-" ? std::nullopt : std::optional(parse<double>(time));
        const auto count = read<std::int64_t>(std::cin);
        const std::vector<motkit::Track> tracks = advance(tracker, dt, count);
        std::cout << tracks.size() << ' ' << tracker.dropped_detections() << '\n';
        for (const motkit::Track& track : tracks) write(track);
        std::cout.flush();
    }
}

}  // namespace

int main(int count, char** words) try {
    const std::span<char*> arguments(words, static_cast<std::size_t>(count));
    if (arguments.size() != 2 && arguments.size() != 6) {
        std::cerr
            << "usage: track_api fps [iou_threshold min_hits max_age keep_lost]\n";
        return 2;
    }
    motkit::Options options;
    if (arguments.size() == 6) {
        options = {
            .iou_threshold = parse<double>(arguments[2]),
            .min_hits = parse<std::int64_t>(arguments[3]),
            .max_age = parse<double>(arguments[4]),
            .keep_lost = parse<double>(arguments[5]),
        };
    }
    run(motkit::Tracker(parse<double>(arguments[1]), options));
    return 0;
} catch (const std::exception& error) {
    std::cerr << "track_api: " << error.what() << '\n';
    return 1;
}
