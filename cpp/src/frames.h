// The frames of a video on their way through the program. They are read in a thread of
// their own and written in another one, so the program does not wait for the codec.
// Each frame of the memory is read, worked on, written and read into again. A limited
// number of frames waits between a thread and the program, so a slow step holds up the
// ones before it and no frame is lost. The program takes the frames of one run of the
// detector together, its batch, so as many are read ahead.
#pragma once

#include <atomic>
#include <cstddef>
#include <exception>
#include <opencv2/core.hpp>
#include <thread>
#include <vector>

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
    // Frames that wait to be written; more add latency, as in video.py.
    static constexpr std::size_t kToWrite = 1;
    // The one that is read and the one that is written; a batch that waits to be taken,
    // one that the program works on and one that it has started the detector on; and
    // those that wait to be written.
    static constexpr std::size_t slots_for(std::size_t batch) {
        return 2 + 3 * batch + kToWrite;
    }

    // Starts to read. Without a sink nothing is written. Both must outlive this.
    Frames(FrameSource& source, FrameSink* sink, std::size_t batch = 1);
    Frames(const Frames&) = delete;
    Frames& operator=(const Frames&) = delete;
    // Writes all frames that were given back and ends the threads.
    ~Frames();

    // The next frame, or a null pointer after the last one. An error of reading is
    // thrown after the frames before it were taken, an error of writing at once.
    cv::Mat* take();

    // Gives back a frame that was taken, to be written; waits while `kToWrite` frames
    // wait for that. The frames are written in the order in which they are given. The
    // frame is not to be touched any more.
    void give(const cv::Mat* frame);

    // Waits until all frames that were given are written; throws what writing threw.
    void finish();

private:
    void read_all(FrameSource& source);
    void write_all(FrameSink& sink);

    std::vector<cv::Mat> slots_;
    // Numbers of slots: those to read into, those that were read, those to write.
    Channel<std::size_t> free_;
    Channel<std::size_t> read_;
    Channel<std::size_t> to_write_{kToWrite};
    std::exception_ptr read_error_;   // set before `read_` is closed
    std::exception_ptr write_error_;  // set before `write_failed_`
    std::atomic<bool> write_failed_ = false;
    bool writes_;
    std::thread reader_;
    std::thread writer_;
};
