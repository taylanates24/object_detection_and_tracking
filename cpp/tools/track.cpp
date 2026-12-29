// Runs the tracker for the tests, one frame after the other.
//
//   track iou_threshold min_hits max_age keep_lost
//
// A frame on the standard input is `dt count` and one line for every detection,
// `y1 x1 y2 x2 label score`. A count of -1 says that the detector did not run. The
// answer is `count dropped`, the live tracks and the detections dropped so far, and
// one line for every track, `id y1 x1 y2 x2 label score confirmed lost age visible`.

#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <vector>

#include "numbers.h"
#include "tracker.h"

namespace {

std::vector<Detection> read_detections(std::int64_t count) {
    std::vector<Detection> found;
    for (std::int64_t row = 0; row < count; ++row) {
        Detection detection{};
        for (double& side : detection.box) side = read<double>(std::cin);
        detection.label = read<std::int64_t>(std::cin);
        detection.score = read<double>(std::cin);
        found.push_back(detection);
    }
    return found;
}

void write(const Track& track, bool shown) {
    std::cout << track.id;
    for (const double side : track.box) std::cout << ' ' << text_of(side);
    std::cout << ' ' << track.label << ' ' << text_of(track.score) << ' '
              << track.confirmed << ' ' << track.lost << ' ' << text_of(track.age)
              << ' ' << shown << '\n';
}

void run(const TrackerConfig& config, double keep_lost) {
    Tracker tracker(config);
    while (std::cin >> std::ws, !std::cin.eof()) {
        const auto dt = read<double>(std::cin);
        const auto count = read<std::int64_t>(std::cin);
        const std::vector<Detection> found = read_detections(count);
        const std::vector<Track> tracks =
            tracker.update(count < 0 ? nullptr : &found, dt);
        std::cout << tracks.size() << ' ' << tracker.dropped_detections() << '\n';
        for (const Track& track : tracks) {
            write(track, !visible({track}, keep_lost, dt).empty());
        }
        std::cout.flush();
    }
}

}  // namespace

int main(int count, char** words) try {
    const std::span<char*> arguments(words, static_cast<std::size_t>(count));
    if (arguments.size() != 5) {
        std::cerr << "usage: track iou_threshold min_hits max_age keep_lost\n";
        return 2;
    }
    const TrackerConfig config{
        .iou_threshold = parse<double>(arguments[1]),
        .min_hits = parse<std::int64_t>(arguments[2]),
        .max_age = parse<double>(arguments[3]),
    };
    run(config, parse<double>(arguments[4]));
    return 0;
} catch (const std::exception& error) {
    std::cerr << "track: " << error.what() << '\n';
    return 1;
}
