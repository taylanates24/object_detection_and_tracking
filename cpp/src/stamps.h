// When the stages of every frame started and ended, for scripts/bench_program.py. The
// names are those of its turns of the Python program, and so is the clock: steady_clock
// is CLOCK_MONOTONIC on Linux, as time.perf_counter.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <utility>
#include <vector>

enum class Stage : std::uint8_t {
    kLoad,
    kDecode,
    kRead,  // waiting for a decoded frame
    kPreprocess,
    kSubmit,
    kWait,
    kPostprocess,
    kTracker,
    kDrawing,
    kWrite,  // handing a frame over to be written
    kEncode,
    kClose,
    kDue,   // when a live source would have given the frame; it has no length
    kPace,  // waiting for that moment
    kCount,
};

class Stamps {
public:
    using Clock = std::chrono::steady_clock;

    // Notes a stage that started at `start` and ends now, or at `end`. The nth time of
    // a stage is that of the nth frame. A stage is noted by one thread only, so the
    // threads of a program need no lock.
    void add(Stage stage, Clock::time_point start) { add(stage, start, Clock::now()); }
    void add(Stage stage, Clock::time_point start, Clock::time_point end) {
        spans_.at(static_cast<std::size_t>(stage)).emplace_back(start, end);
    }

    // Of every run of the engine: whether it was one piece.
    void graphed(bool one_piece) { graphed_.push_back(one_piece); }

    // Of every frame: how many tracks were drawn.
    void shown(std::size_t tracks) { tracks_.push_back(tracks); }

    // Writes the record of a run from `start` to `end`, as JSON. No thread may note
    // anything any more.
    void write(std::ostream& out, Clock::time_point start, Clock::time_point end) const;

private:
    using Span = std::pair<Clock::time_point, Clock::time_point>;

    std::array<std::vector<Span>, static_cast<std::size_t>(Stage::kCount)> spans_;
    std::vector<std::size_t> tracks_;
    std::vector<bool> graphed_;
};

// Notes the stage if there is somewhere to note it.
inline void note(Stamps* stamps, Stage stage, Stamps::Clock::time_point start) {
    if (stamps != nullptr) stamps->add(stage, start);
}
