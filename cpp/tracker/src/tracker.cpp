#include "motkit/core/tracker.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <string>

#include "motkit/core/matching.h"

namespace motkit::core {

namespace {

constexpr double kTimeTolerance = 1e-6;  // seconds, for the rounding of summed times

// Whether an age is at most `limit`, counted in whole frames: less than half a frame
// over it.
bool within(double age, double limit, double dt) {
    return age < limit + dt / 2 - kTimeTolerance;
}

bool can_be_used(const Detection& detection) {
    const Box& box = detection.box;
    const bool finite =
        std::ranges::all_of(box, [](double side) { return std::isfinite(side); });
    return finite && box[2] > box[0] && box[3] > box[1] &&
           std::isfinite(detection.score);
}

}  // namespace

std::vector<Track> visible(const std::vector<Track>& tracks, double keep_lost,
                           double dt) {
    std::vector<Track> shown;
    std::ranges::copy_if(tracks, std::back_inserter(shown), [&](const Track& track) {
        return track.confirmed && (!track.lost || within(track.age, keep_lost, dt));
    });
    return shown;
}

std::vector<Track> Tracker::update(const std::vector<Detection>* found, double dt) {
    if (!(dt > 0 && std::isfinite(dt))) {
        throw std::invalid_argument("dt must be a positive number of seconds, got " +
                                    std::to_string(dt));
    }
    const kalman::Covariance noise = kalman::process_noise(dt, config_.motion_noise);
    for (Entry& entry : entries_) {
        kalman::predict(entry.state, dt, noise);
        entry.age += dt;
    }
    if (found != nullptr) associate(usable(*found), dt);
    return report();
}

// A score that is not finite would stay in the label vote of its track for good.
std::vector<Detection> Tracker::usable(const std::vector<Detection>& found) {
    std::vector<Detection> kept;
    kept.reserve(found.size());
    std::ranges::copy_if(found, std::back_inserter(kept), can_be_used);
    dropped_detections_ += std::ssize(found) - std::ssize(kept);
    return kept;
}

std::vector<Pair> Tracker::matches(const std::vector<Detection>& found) const {
    std::vector<Box> predicted;
    predicted.reserve(entries_.size());
    for (const Entry& entry : entries_) predicted.push_back(box_of(entry.state));
    return match(predicted, found, config_.iou_threshold);
}

// Gives the detections to tracks, removes old tracks and starts new ones.
void Tracker::associate(const std::vector<Detection>& found, double dt) {
    std::vector<bool> used(found.size(), false);
    const std::vector<Pair> pairs = matches(found);
    for (Entry& entry : entries_) entry.lost = true;
    for (const auto& [row, column] : pairs) {
        correct(entries_[row], found[column]);
        used[column] = true;
    }
    std::erase_if(entries_, [&](const Entry& entry) {
        return !within(entry.age, config_.max_age, dt);
    });
    for (std::size_t row = 0; row < found.size(); ++row) {
        if (!used[row]) add(found[row]);
    }
}

// The label is a weighted majority vote (Boyer and Moore, 1991), see `_voted` in
// Python: another label takes the score away, and below zero it takes over.
void Tracker::correct(Entry& entry, const Detection& found) {
    kalman::correct(entry.state, found.box);
    const double count =
        entry.weight + (found.label == entry.label ? found.score : -found.score);
    if (count < 0) entry.label = found.label;
    entry.weight = std::abs(count);
    entry.score = found.score;
    entry.hits += 1;
    entry.age = 0;
    entry.lost = false;
}

void Tracker::add(const Detection& found) {
    entries_.push_back({
        .state = kalman::start(found.box, config_.motion_noise),
        .id = next_id_++,
        .label = found.label,
        .weight = found.score,
        .score = found.score,
        .hits = 1,
        .age = 0,
        .lost = false,
    });
}

std::vector<Track> Tracker::report() const {
    std::vector<Track> tracks;
    tracks.reserve(entries_.size());
    for (const Entry& entry : entries_) {
        tracks.push_back({
            .id = entry.id,
            .box = box_of(entry.state),
            .score = entry.score,
            .label = entry.label,
            .confirmed = entry.hits >= config_.min_hits,
            .lost = entry.lost,
            .age = entry.age,
        });
    }
    return tracks;
}

}  // namespace motkit::core
