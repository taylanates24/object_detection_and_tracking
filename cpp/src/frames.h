// The frames of a video on their way through the program. They are read in a thread of
// their own and written in another one, so the program does not wait for the codec.
// There is memory for `kSlots` frames; each is read, worked on, written and read into
// again. `kAhead` frames at most wait between a thread and the program, so a slow step
// holds up the ones before it and no frame is lost.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <exception>
#include <opencv2/core.hpp>
#include <thread>

#include "channel.h"

// Where the frames come from. `read` is only called in the reading thread.
class FrameSource {
public:
    FrameSource() = default;
    FrameSource(const FrameSource&) = delete;
    FrameSource& operator=(const FrameSource&) = delete;
    virtual ~FrameSource() = default;

    // Puts the next frame into `frame`; false after the last one.
    virtual bool read(cv::Mat& frame) = 0;
};

// Where the frames go. `write` is only called in the writing thread.
class FrameSink {
public:
    FrameSink() = default;
    FrameSink(const FrameSink&) = delete;
    FrameSink& operator=(const FrameSink&) = delete;
    virtual ~FrameSink() = default;

    virtual void write(const cv::Mat& frame) = 0;
};

class Frames {
public:
    // Frames that wait between a thread and the program, on the way in and on the way
    // out; more add latency, as in video.py.
    static constexpr std::size_t kAhead = 1;
    // One that is read, one that the program works on, one that it has started the
    // detector on, one that is written, and those that wait.
    static constexpr std::size_t kSlots = 4 + 2 * kAhead;

    // Starts to read. Without a sink nothing is written. Both must outlive this.
    Frames(FrameSource& source, FrameSink* sink);
    Frames(const Frames&) = delete;
    Frames& operator=(const Frames&) = delete;
    // Writes all frames that were given back and ends the threads.
    ~Frames();

    // The next frame, or a null pointer after the last one. An error of reading is
    // thrown after the frames before it were taken, an error of writing at once.
    cv::Mat* take();

    // Gives back a frame that was taken, to be written; waits while `kAhead` frames
    // wait for that. The frames are written in the order in which they are given. The
    // frame is not to be touched any more.
    void give(const cv::Mat* frame);

    // Waits until all frames that were given are written; throws what writing threw.
    void finish();

private:
    void read_all(FrameSource& source);
    void write_all(FrameSink& sink);

    std::array<cv::Mat, kSlots> slots_;
    // Numbers of slots: those to read into, those that were read, those to write.
    Channel<std::size_t> free_;
    Channel<std::size_t> read_{kAhead};
    Channel<std::size_t> to_write_{kAhead};
    std::exception_ptr read_error_;   // set before `read_` is closed
    std::exception_ptr write_error_;  // set before `write_failed_`
    std::atomic<bool> write_failed_ = false;
    bool writes_;
    std::thread reader_;
    std::thread writer_;
};
