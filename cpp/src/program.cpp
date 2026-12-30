#include "program.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <format>
#include <iostream>
#include <optional>
#include <string_view>
#include <utility>

#include "drawing.h"
#include "frames.h"
#include "picture.h"
#include "tracker.h"
#include "video.h"

namespace {

// Set by the handler of Ctrl+C, so it has to be a global that needs no lock.
std::atomic<bool> interrupted = false;  // NOLINT(*-avoid-non-const-global-variables)
static_assert(std::atomic<bool>::is_always_lock_free);

extern "C" void on_interrupt(int /*signal*/) { interrupted = true; }

// While this is alive, Ctrl+C stops the run instead of the process, so that the output
// video can be completed. A second one ends the process. As Python, it leaves a
// signal alone that the program was started to ignore.
class CatchInterrupt {
public:
    CatchInterrupt() {
        interrupted = false;
        sigaction(SIGINT, nullptr, &previous_);
        if (previous_.sa_handler == SIG_IGN) return;
        struct sigaction action {};
        action.sa_handler = on_interrupt;
        action.sa_flags = static_cast<int>(SA_RESETHAND | SA_RESTART);
        sigemptyset(&action.sa_mask);
        sigaction(SIGINT, &action, nullptr);
    }
    CatchInterrupt(const CatchInterrupt&) = delete;
    CatchInterrupt& operator=(const CatchInterrupt&) = delete;
    ~CatchInterrupt() { sigaction(SIGINT, &previous_, nullptr); }

private:
    struct sigaction previous_ {};
};

Picture picture_of(const cv::Mat& frame) {
    if (frame.type() != CV_8UC3 || !frame.isContinuous()) {
        throw VideoError("a frame of the video is not blue, green, red in one piece");
    }
    return {{frame.data, frame.total() * 3}, {frame.rows, frame.cols}};
}

// A frame, and what finds the objects in it, unless it is skipped.
struct Work {
    cv::Mat* frame;
    std::optional<Started> found_by;
};

// The frames of one video on their way from the detector to the output.
class Loop {
public:
    Loop(Frames& frames, const Settings& settings, const LoadedDetector& loaded,
         double fps)
        : frames_(frames),
          settings_(settings),
          loaded_(loaded),
          tracker_(settings.tracker),
          dt_(1 / fps) {}

    // Works on every frame. The detector starts on a frame before the one before it
    // is tracked and drawn.
    void run() {
        std::optional<Work> pending = next();
        while (pending) {
            std::optional<Work> following;
            try {
                following = next();
            } catch (const std::exception&) {
                finish(*pending);  // it was read before the error
                throw;
            }
            finish(*pending);
            pending = std::move(following);
        }
    }

    std::int64_t written() const { return written_; }
    std::int64_t dropped() const { return tracker_.dropped_detections(); }

private:
    // Takes the next frame and starts the detector on it.
    std::optional<Work> next() {
        if (interrupted) throw Interrupted{};
        cv::Mat* frame = frames_.take();
        if (frame == nullptr) return std::nullopt;
        Work work{frame, std::nullopt};
        if (settings_.detects_on(read_++)) {
            work.found_by = loaded_.detector->start(picture_of(*frame));
        }
        return work;
    }

    // Tracks the objects of a frame, draws them into it and gives it to be written.
    void finish(const Work& work) {
        std::vector<Detection> found;
        if (work.found_by) found = work.found_by->detect();
        const auto tracks = tracker_.update(work.found_by ? &found : nullptr, dt_);
        draw_tracks(*work.frame, visible(tracks, settings_.keep_lost, dt_),
                    loaded_.class_names);
        frames_.give(work.frame);
        ++written_;
    }

    Frames& frames_;
    const Settings& settings_;
    const LoadedDetector& loaded_;
    Tracker tracker_;
    double dt_;  // seconds from a frame to the next
    std::int64_t read_ = 0;
    std::int64_t written_ = 0;
};

// What a run did.
struct Done {
    std::int64_t frames = 0;
    std::int64_t expected = 0;  // as the header of the video states
    double seconds = 0;         // from reading the first frame to writing the last
    std::int64_t dropped = 0;   // detections that the tracker could not use
};

// Logs what a run did, and warns about what was lost.
void report(const Done& done) {
    if (done.frames > 0) {
        std::cerr << std::format("INFO: frames: {}; {:.1f} frames a second\n",
                                 done.frames,
                                 static_cast<double>(done.frames) / done.seconds);
    } else {
        std::cerr << "WARNING: no frame could be read\n";
    }
    if (done.frames < done.expected) {
        std::cerr << std::format(
            "WARNING: only {} of the {} frames of the video were read; it may be "
            "damaged\n",
            done.frames, done.expected);
    }
    if (done.dropped > 0) {
        std::cerr << std::format(
            "WARNING: dropped detections: {} (no finite score, or no box with an "
            "area)\n",
            done.dropped);
    }
}

// Works on all frames of the video; `output` may be a null pointer.
Done track_video(InputVideo& video, FrameSink* output, const Settings& settings,
                 const LoadedDetector& loaded) {
    Done done{.expected = video.frame_count()};
    const double fps = video.fps();
    const CatchInterrupt caught;
    const auto start = std::chrono::steady_clock::now();
    Frames frames(video, output);
    Loop loop(frames, settings, loaded, fps);
    loop.run();
    frames.finish();
    done.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    done.frames = loop.written();
    done.dropped = loop.dropped();
    return done;
}

// The config file that the command line names, or nothing if it makes no sense.
std::optional<std::string> config_path(std::span<char* const> arguments) {
    constexpr std::string_view kOption = "--infer_cfg";
    std::string path = "inference.yaml";
    for (std::size_t at = 1; at < arguments.size(); ++at) {
        const std::string_view argument = arguments[at];
        if (argument == kOption && at + 1 < arguments.size()) {
            path = arguments[++at];
        } else if (argument.starts_with("--infer_cfg=")) {
            path = argument.substr(kOption.size() + 1);
        } else {
            return std::nullopt;
        }
    }
    return path;
}

}  // namespace

void run(const Config& config, const Load& load) {
    InputVideo video(config.input_video);
    check_output(config.output_video, config.input_video);
    const LoadedDetector loaded = load(config.detector);
    std::optional<OutputVideo> output;
    if (config.output_video) output.emplace(*config.output_video, video);
    const Done done =
        track_video(video, output ? &*output : nullptr, config.tracking, loaded);
    output.reset();  // the file is complete before anything is said about it
    report(done);
}

int run_command_line(std::span<char* const> arguments, const Load& load) {
    const std::optional<std::string> path = config_path(arguments);
    if (!path) {
        std::cerr << "usage: " << arguments[0] << " [--infer_cfg inference.yaml]\n";
        return 2;
    }
    try {
        run(read_config(*path), load);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (const Interrupted&) {
        std::cerr << "interrupted\n";
        return 130;
    }
}
