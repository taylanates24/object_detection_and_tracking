// A tracker for the boxes of an object detector: it follows them from frame to frame
// and gives every object an id that stays.
//
//     motkit::Tracker tracker(30);  // the frame rate of the video
//     for (const std::vector<motkit::Detection>& found : frames) {
//         for (const motkit::Track& track : tracker.update(found)) {
//             // track.id, track.box
//         }
//     }
//
// Boxes are x1, y1, x2, y2 in pixels and times are in seconds. It needs only the C++
// standard library, and gives the same numbers as the Python tracker of motkit, to
// the last bit, on x86-64 with the compiler flags that the library sets itself.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace motkit {

// x1, y1, x2, y2.
using Box = std::array<double, 4>;

// One box that the detector found.
struct Detection {
    Box box{};  // x1, y1, x2, y2
    double score = 1.0;
    std::int64_t label = 0;
};

// An object that is followed, after a frame.
struct Track {
    std::int64_t id;
    Box box;
    double score;        // of the last matched detection
    std::int64_t label;  // voted over all matched detections
    bool lost;           // the detector did not find it; the box is predicted
};

struct Options {
    double iou_threshold = 0.2;  // least overlap of a detection with its track
    std::int64_t min_hits = 2;   // detections that confirm a track, with the first one
    double max_age = 1.0;        // seconds without a detection until a track is removed
    double keep_lost = 0.1;      // seconds for which a lost track is still returned
};

// Follows the objects of one video; use one tracker per video.
//
// `update` and `skip` return the tracks to show: those that `min_hits` detections
// have confirmed, and the lost ones among them for `keep_lost` seconds. A new object is
// therefore not returned at once. `dt` is the time since the frame before in seconds,
// for videos whose frames are not evenly spaced; without it a frame takes 1 / fps.
class Tracker {
public:
    // Throws `std::invalid_argument` for a frame rate or an option that makes no
    // sense.
    explicit Tracker(double fps, const Options& options = {});
    ~Tracker();
    Tracker(Tracker&&) noexcept;
    Tracker& operator=(Tracker&&) noexcept;

    // A frame on which the detector ran; `found` is empty if it found nothing. A
    // detection without a finite score and a box with an area is dropped and counted.
    std::vector<Track> update(const std::vector<Detection>& found);
    std::vector<Track> update(const std::vector<Detection>& found, double dt);

    // A frame on which the detector did not run: the tracks only move.
    std::vector<Track> skip();
    std::vector<Track> skip(double dt);

    // How many detections were dropped so far. A high number usually means boxes in
    // another order, such as x, y, width, height.
    std::int64_t dropped_detections() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace motkit
