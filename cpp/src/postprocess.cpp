#include "postprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace {

struct Candidate {
    std::size_t row;
    std::size_t label;
    float score;
};

// The first class with the best score; one that is not a number counts as the best.
Candidate best_class(std::span<const float> scores, std::size_t row) {
    std::size_t best = 0;
    for (std::size_t label = 0; label < scores.size(); ++label) {
        if (std::isnan(scores[label])) return {row, label, scores[label]};
        if (scores[label] > scores[best]) best = label;
    }
    return {row, best, scores[best]};
}

// By label, then the best score first; what is not a number is the last of its label.
bool comes_before(const Candidate& first, const Candidate& second) {
    if (first.label != second.label) return first.label < second.label;
    if (std::isnan(first.score)) return false;
    return std::isnan(second.score) || first.score > second.score;
}

void check(const Outputs& outputs) {
    const std::size_t rows = outputs.boxes.size() / 4;
    if (outputs.classes == 0 || outputs.boxes.size() % 4 != 0 ||
        outputs.scores.size() != rows * outputs.classes) {
        throw std::invalid_argument(
            "the outputs must be 4 sides and one score of every class for each box");
    }
}

}  // namespace

std::vector<Detection> postprocess(const Outputs& outputs, const Scale& scale,
                                   double score_threshold) {
    check(outputs);
    // float, as NumPy compares and divides an array of float32 with a Python number
    const auto threshold = static_cast<float>(score_threshold);
    const auto scale_x = static_cast<float>(scale.x);
    const auto scale_y = static_cast<float>(scale.y);

    std::vector<Candidate> candidates;
    for (std::size_t row = 0; row < outputs.boxes.size() / 4; ++row) {
        const Candidate candidate = best_class(
            outputs.scores.subspan(row * outputs.classes, outputs.classes), row);
        if (!(candidate.score <= threshold)) candidates.push_back(candidate);
    }
    std::ranges::stable_sort(candidates, comes_before);

    std::vector<Detection> found;
    found.reserve(candidates.size());
    for (const Candidate& candidate : candidates) {
        const auto box = outputs.boxes.subspan(candidate.row * 4, 4);
        found.push_back({
            .box = {box[1] / scale_y, box[0] / scale_x, box[3] / scale_y,
                    box[2] / scale_x},
            .score = candidate.score,
            .label = static_cast<std::int64_t>(candidate.label),
        });
    }
    return found;
}
