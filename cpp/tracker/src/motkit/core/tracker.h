// Follows the boxes of an object detector from frame to frame, as
// motkit/tracking/tracker.py does, which explains it. Times are in seconds.
#pragma once

#include <cstdint>
#include <vector>

#include "motkit/core/assignment.h"
#include "motkit/core/detections.h"
#include "motkit/core/kalman.h"

namespace motkit::core {

struct TrackerConfig {
    double iou_threshold = 0.2;  // least overlap of a detection with its track
    std::int64_t min_hits = 2;   // detections that confirm a track, with the first one
    double max_age = 1.0;        // seconds without a detection until a track is removed
    kalman::MotionNoise motion_noise = {};
};

// A live track after a frame.
struct Track {
    std::int64_t id;
    Box box;
    double score;        // of the last matched detection
    std::int64_t label;  // voted over all matched detections
    bool confirmed;      // matched `min_hits` times
    bool lost;           // the last detector run did not find it
    double age;          // seconds since the last match
};

// The confirmed tracks; lost ones for `keep_lost` seconds at most. `dt` is that of
// the frame.
std::vector<Track> visible(const std::vector<Track>& tracks, double keep_lost,
                           double dt);

// Gives every object an id that stays while the object is followed.
class Tracker {
public:
    explicit Tracker(const TrackerConfig& config = {}) : config_(config) {}

    // Advances by `dt` seconds and returns all live tracks. `found` is a null pointer
    // if the detector did not run on this frame: the tracks only move. If it ran and
    // found nothing, they are lost.
    std::vector<Track> update(const std::vector<Detection>* found, double dt);

    // The detections without a finite score and a box with an area.
    std::int64_t dropped_detections() const { return dropped_detections_; }

private:
    struct Entry {
        kalman::State state;
        std::int64_t id;
        std::int64_t label;
        double weight;  // of the label vote
        double score;
        std::int64_t hits;
        double age;
        bool lost;
    };

    static void correct(Entry& entry, const Detection& found);
    std::vector<Detection> usable(const std::vector<Detection>& found);
    std::vector<Pair> matches(const std::vector<Detection>& found) const;
    void associate(const std::vector<Detection>& found, double dt);
    void add(const Detection& found);
    std::vector<Track> report() const;

    TrackerConfig config_;
    std::vector<Entry> entries_;
    std::int64_t next_id_ = 0;
    std::int64_t dropped_detections_ = 0;
};

}  // namespace motkit::core
