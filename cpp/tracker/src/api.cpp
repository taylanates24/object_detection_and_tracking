// The public tracker on top of the core, which keeps boxes as y1, x1, y2, x2.
#include <cmath>
#include <stdexcept>
#include <string>

#include "motkit/core/tracker.h"
#include "motkit/tracker.h"

// With these options of the compiler the numbers differ from those of Python, and a
// box that is not finite is no longer found.
#if defined(__FAST_MATH__) || defined(__ASSOCIATIVE_MATH__) || \
    defined(__RECIPROCAL_MATH__) ||                            \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "motkit must be built without -ffast-math and the options that it stands for"
#endif

namespace motkit {
namespace {

void require(bool holds, const char* name, const char* needed, double got) {
    if (holds) return;
    throw std::invalid_argument(std::string(name) + " must be " + needed + ", got " +
                                std::to_string(got));
}

// The rules of the config file of the program (`motkit/config.py`).
core::TrackerConfig checked(double fps, const Options& options) {
    require(fps > 0 && std::isfinite(fps), "fps", "a positive number", fps);
    require(options.iou_threshold > 0 && options.iou_threshold <= 1, "iou_threshold",
            "above 0 and at most 1", options.iou_threshold);
    require(options.min_hits >= 1, "min_hits", "1 or more",
            static_cast<double>(options.min_hits));
    require(options.max_age >= 0 && std::isfinite(options.max_age), "max_age",
            "a number of seconds, 0 or more", options.max_age);
    require(options.keep_lost >= 0 && std::isfinite(options.keep_lost), "keep_lost",
            "a number of seconds, 0 or more", options.keep_lost);
    return {
        .iou_threshold = options.iou_threshold,
        .min_hits = options.min_hits,
        .max_age = options.max_age,
    };
}

// x1, y1, x2, y2 to y1, x1, y2, x2, and back.
Box swapped(const Box& box) { return {box[1], box[0], box[3], box[2]}; }

std::vector<core::Detection> for_core(const std::vector<Detection>& found) {
    std::vector<core::Detection> detections;
    detections.reserve(found.size());
    for (const Detection& one : found) {
        detections.push_back({swapped(one.box), one.score, one.label});
    }
    return detections;
}

}  // namespace

struct Tracker::State {
    core::Tracker tracker;
    double frame_time;  // seconds
    double keep_lost;   // seconds

    std::vector<Track> advance(const std::vector<core::Detection>* found, double dt) {
        std::vector<Track> shown;
        for (const core::Track& track :
             core::visible(tracker.update(found, dt), keep_lost, dt)) {
            shown.push_back(
                {track.id, swapped(track.box), track.score, track.label, track.lost});
        }
        return shown;
    }
};

Tracker::Tracker(double fps, const Options& options)
    : state_(std::make_unique<State>(core::Tracker(checked(fps, options)), 1 / fps,
                                     options.keep_lost)) {}

Tracker::~Tracker() = default;
Tracker::Tracker(Tracker&&) noexcept = default;
Tracker& Tracker::operator=(Tracker&&) noexcept = default;

std::vector<Track> Tracker::update(const std::vector<Detection>& found) {
    return update(found, state_->frame_time);
}

std::vector<Track> Tracker::update(const std::vector<Detection>& found, double dt) {
    const std::vector<core::Detection> detections = for_core(found);
    return state_->advance(&detections, dt);
}

std::vector<Track> Tracker::skip() { return skip(state_->frame_time); }

std::vector<Track> Tracker::skip(double dt) { return state_->advance(nullptr, dt); }

std::int64_t Tracker::dropped_detections() const {
    return state_->tracker.dropped_detections();
}

}  // namespace motkit
