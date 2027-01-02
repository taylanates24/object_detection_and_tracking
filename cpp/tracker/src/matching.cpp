#include "motkit/core/matching.h"

#include <algorithm>

namespace motkit::core {

namespace {

// The area of a box; one turned inside out has none.
double area(const Box& box) {
    return std::max(box[2] - box[0], 0.0) * std::max(box[3] - box[1], 0.0);
}

}  // namespace

double iou(const Box& first, const Box& second) {
    const double shared = area({
        std::max(first[0], second[0]),
        std::max(first[1], second[1]),
        std::min(first[2], second[2]),
        std::min(first[3], second[3]),
    });
    const double joined = area(first) + area(second) - shared;
    return joined > 0 ? shared / joined : 0.0;
}

std::vector<Pair> match(const std::vector<Box>& tracks,
                        const std::vector<Detection>& detections, double threshold) {
    Matrix overlap{tracks.size(), detections.size(), {}};
    overlap.values.reserve(tracks.size() * detections.size());
    for (const Box& track : tracks) {
        for (const Detection& detection : detections) {
            overlap.values.push_back(iou(track, detection.box));
        }
    }
    std::vector<Pair> pairs = best_assignment(overlap);
    std::erase_if(pairs, [&](const Pair& pair) {
        return !(overlap(pair.row, pair.column) >= threshold);
    });
    return pairs;
}

}  // namespace motkit::core
