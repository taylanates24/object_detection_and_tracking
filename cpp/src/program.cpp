#include "program.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

#include "drawing.h"
#include "frames.h"
#include "picture.h"
#include "stamps.h"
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

// The video with the reading of each frame noted.
class TimedSource : public FrameSource {
public:
    TimedSource(FrameSource& source, Stamps& stamps)
        : source_(source), stamps_(stamps) {}

    bool read(cv::Mat& frame) override {
        const auto start = Stamps::Clock::now();
        if (!source_.read(frame)) return false;
        stamps_.add(Stage::kDecode, start);
        return true;
    }

private:
    FrameSource& source_;
    Stamps& stamps_;
};

// The output with the writing of each frame noted.
class TimedSink : public FrameSink {
public:
    TimedSink(FrameSink& sink, Stamps& stamps) : sink_(sink), stamps_(stamps) {}

    void write(const cv::Mat& frame) override {
        const auto start = Stamps::Clock::now();
        sink_.write(frame);
        stamps_.add(Stage::kEncode, start);
    }

private:
    FrameSink& sink_;
    Stamps& stamps_;
};

// How the frames of a run are worked on.
struct Pace {
    double fps;
    const RunOptions& options;
    Stamps* stamps;  // a null pointer if nothing is noted
};

// A frame, and what finds the objects in it, unless it is skipped.
struct Work {
    cv::Mat* frame;
    std::optional<Started> found_by;
};

// The frames of one video on their way from the detector to the output.
class Loop {
public:
    Loop(Frames& frames, const Settings& settings, const LoadedDetector& loaded,
         const Pace& pace)
        : frames_(frames),
          settings_(settings),
          loaded_(loaded),
          tracker_(settings.tracker),
          dt_(1 / pace.fps),
          real_time_(pace.options.real_time),
          overlap_(pace.options.overlap),
          stamps_(pace.stamps) {}

    // Works on every frame. The detector starts on a frame before the one before it
    // is tracked and drawn.
    void run() {
        std::optional<Work> pending = next();
        if (!overlap_) {
            for (; pending; pending = next()) finish(*pending);
        }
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
        const auto start = Stamps::Clock::now();
        cv::Mat* frame = frames_.take();
        if (frame == nullptr) return std::nullopt;
        note(stamps_, Stage::kRead, start);
        if (real_time_) wait_until_due();
        Work work{frame, std::nullopt};
        if (settings_.detects_on(read_++)) {
            work.found_by = loaded_.detector->start(picture_of(*frame));
        }
        return work;
    }

    // Waits for the moment at which a live source would give the next frame; the
    // first one is there at once.
    void wait_until_due() {
        const auto now = Stamps::Clock::now();
        if (read_ == 0) first_ = now;
        const std::chrono::duration<double> after(static_cast<double>(read_) * dt_);
        const auto due =
            first_ + std::chrono::duration_cast<Stamps::Clock::duration>(after);
        std::this_thread::sleep_until(due);
        if (stamps_ == nullptr) return;
        stamps_->add(Stage::kPace, now);
        stamps_->add(Stage::kDue, due, due);
    }

    // Tracks the objects of a frame, draws them into it and gives it to be written.
    void finish(const Work& work) {
        std::vector<Detection> found;
        if (work.found_by) found = work.found_by->detect();
        auto start = Stamps::Clock::now();
        const auto tracks = tracker_.update(work.found_by ? &found : nullptr, dt_);
        note(stamps_, Stage::kTracker, start);
        const auto shown = visible(tracks, settings_.keep_lost, dt_);
        start = Stamps::Clock::now();
        draw_tracks(*work.frame, shown, loaded_.class_names);
        note(stamps_, Stage::kDrawing, start);
        if (stamps_ != nullptr) stamps_->shown(shown.size());
        start = Stamps::Clock::now();
        frames_.give(work.frame);
        note(stamps_, Stage::kWrite, start);
        ++written_;
    }

    Frames& frames_;
    const Settings& settings_;
    const LoadedDetector& loaded_;
    Tracker tracker_;
    double dt_;  // seconds from a frame to the next
    bool real_time_;
    bool overlap_;
    Stamps* stamps_;
    Stamps::Clock::time_point first_;  // when the first frame was there
    std::int64_t read_ = 0;
    std::int64_t written_ = 0;
};

// What a run did.
struct Done {
    std::int64_t frames = 0;
    std::int64_t expected = 0;  // as the header of the video states
    double seconds = 0;         // from reading the first frame to writing the last
    std::int64_t dropped = 0;   // detections that the tracker could not use
    Stamps::Clock::time_point closing;  // when only the output was left to write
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
                 const LoadedDetector& loaded, const Pace& pace) {
    Done done{.expected = video.frame_count(), .closing = {}};
    FrameSource* source = &video;
    std::optional<TimedSource> timed_source;
    std::optional<TimedSink> timed_sink;
    if (pace.stamps != nullptr) {
        source = &timed_source.emplace(video, *pace.stamps);
        if (output != nullptr) output = &timed_sink.emplace(*output, *pace.stamps);
    }
    const CatchInterrupt caught;
    const auto start = std::chrono::steady_clock::now();
    Frames frames(*source, output);
    Loop loop(frames, settings, loaded, pace);
    loop.run();
    done.closing = Stamps::Clock::now();
    frames.finish();
    done.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    done.frames = loop.written();
    done.dropped = loop.dropped();
    return done;
}

// Writes what was noted in a run that started at `start`.
void save(const Stamps& stamps, const std::string& path,
          Stamps::Clock::time_point start) {
    std::ofstream out(path);
    stamps.write(out, start, Stamps::Clock::now());
    out.close();
    if (!out) throw std::runtime_error(path + ": the times cannot be written here.");
}

// What the command line says.
struct Command {
    std::string config = "inference.yaml";
    RunOptions options;
};

// The command of the command line, or nothing if it makes no sense.
std::optional<Command> parse_command(std::span<char* const> arguments) {
    constexpr std::string_view kConfig = "--infer_cfg=";
    Command command;
    for (std::size_t at = 1; at < arguments.size(); ++at) {
        const std::string_view argument = arguments[at];
        const bool valued = at + 1 < arguments.size();
        if (argument == "--infer_cfg" && valued) {
            command.config = arguments[++at];
        } else if (argument.starts_with(kConfig)) {
            command.config = argument.substr(kConfig.size());
        } else if (argument == "--record" && valued) {
            command.options.record = arguments[++at];
        } else if (argument == "--real-time") {
            command.options.real_time = true;
        } else if (argument == "--no-overlap") {
            command.options.overlap = false;
        } else {
            return std::nullopt;
        }
    }
    return command;
}

}  // namespace

void run(const Config& config, const Load& load, const RunOptions& options) {
    const auto begun = Stamps::Clock::now();
    std::optional<Stamps> stamps;  // it outlives the detector, which notes in it
    if (options.record) stamps.emplace();
    Stamps* const noted = stamps ? &*stamps : nullptr;
    InputVideo video(config.input_video);
    check_output(config.output_video, config.input_video);
    const auto loading = Stamps::Clock::now();
    const LoadedDetector loaded = load(config.detector);
    note(noted, Stage::kLoad, loading);
    loaded.detector->record_to(noted);
    std::unique_ptr<OutputFile> output;
    if (config.output_video) {
        output = open_output(*config.output_video, config.encoder, video);
    }
    const Done done = track_video(video, output.get(), config.tracking, loaded,
                                  {video.fps(), options, noted});
    if (output) output->close();  // the file is complete before anything is said
    note(noted, Stage::kClose, done.closing);
    report(done);
    if (options.record) save(*stamps, *options.record, begun);
}

int run_command_line(std::span<char* const> arguments, const Load& load) {
    const std::optional<Command> command = parse_command(arguments);
    if (!command) {
        std::cerr << "usage: " << arguments[0]
                  << " [--infer_cfg inference.yaml] [--record times.json]"
                     " [--real-time] [--no-overlap]\n";
        return 2;
    }
    try {
        run(read_config(command->config), load, command->options);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (const Interrupted&) {
        std::cerr << "interrupted\n";
        return 130;
    }
}
