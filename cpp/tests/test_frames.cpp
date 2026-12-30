#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <limits>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <thread>
#include <vector>

#include "frames.h"
#include "video.h"

namespace {

void stand_still(int milliseconds) {
    std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
}

// A frame holds its number.
int number_of(const cv::Mat& frame) { return frame.at<std::int32_t>(0, 0); }

class Numbers : public FrameSource {
public:
    explicit Numbers(int count, int fails_at = -1)
        : count_(count), fails_at_(fails_at) {}

    bool read(cv::Mat& frame) override {
        if (next_ == fails_at_) throw std::runtime_error("cannot read");
        if (next_ == count_) return false;
        frame.create(2, 2, CV_32SC1);  // the memory of the slot is used again
        frame.setTo(next_++);
        return true;
    }

private:
    int next_ = 0;
    int count_;
    int fails_at_;
};

// Notes the numbers of the frames as they are when they are done with.
class Written : public FrameSink {
public:
    explicit Written(int milliseconds = 0, int fails_at = -1)
        : milliseconds_(milliseconds), fails_at_(fails_at) {}

    void write(const cv::Mat& frame) override {
        stand_still(milliseconds_);
        if (number_of(frame) == fails_at_) throw std::runtime_error("cannot write");
        numbers.push_back(number_of(frame));
    }

    std::vector<int> numbers;  // to be read once the threads have ended

private:
    int milliseconds_;
    int fails_at_;
};

std::vector<int> up_to(int count) {
    std::vector<int> numbers;
    for (int number = 0; number < count; ++number) numbers.push_back(number);
    return numbers;
}

// Takes every frame and gives it back, each one after the next was taken.
std::vector<int> pass_all(Frames& frames, int milliseconds = 0) {
    std::vector<int> taken;
    cv::Mat* before = nullptr;
    while (cv::Mat* frame = frames.take()) {
        taken.push_back(number_of(*frame));
        stand_still(milliseconds);
        if (before != nullptr) frames.give(before);
        before = frame;
    }
    if (before != nullptr) frames.give(before);
    return taken;
}

TEST(FramesTest, EveryFrameIsTakenAndWrittenInItsOrder) {
    for (const int count : {0, 1, 2, 8, 9, 100}) {
        Numbers source(count);
        Written sink;
        Frames frames(source, &sink);

        EXPECT_EQ(pass_all(frames), up_to(count));
        frames.finish();
        EXPECT_EQ(sink.numbers, up_to(count));
    }
}

// The reader is faster than the writer: it must wait for the slot of a frame.
TEST(FramesTest, NoFrameIsReadIntoOneThatIsNotWrittenYet) {
    Numbers source(40);
    Written sink(2);
    Frames frames(source, &sink);

    pass_all(frames);
    frames.finish();

    EXPECT_EQ(sink.numbers, up_to(40));
}

TEST(FramesTest, NoFrameIsLostWhenTheProgramIsTheSlowOne) {
    Numbers source(30);
    Written sink;
    Frames frames(source, &sink);

    EXPECT_EQ(pass_all(frames, 2), up_to(30));
    frames.finish();
    EXPECT_EQ(sink.numbers, up_to(30));
}

TEST(FramesTest, WithoutASinkTheSlotsAreReadIntoAgain) {
    Numbers source(30);
    Frames frames(source, nullptr);

    EXPECT_EQ(pass_all(frames), up_to(30));
    frames.finish();
}

TEST(FramesTest, AnErrorOfReadingComesAfterTheFramesBeforeIt) {
    Numbers source(30, 12);
    Written sink;
    std::vector<int> taken;
    {
        Frames frames(source, &sink);
        EXPECT_THROW(
            {
                while (cv::Mat* frame = frames.take()) {
                    taken.push_back(number_of(*frame));
                    frames.give(frame);
                }
            },
            std::runtime_error);
    }
    EXPECT_EQ(taken, up_to(12));
    EXPECT_EQ(sink.numbers, up_to(12));
}

TEST(FramesTest, AnErrorOfWritingStopsTheRun) {
    Numbers source(1000);
    Written sink(1, 5);
    Frames frames(source, &sink);

    EXPECT_THROW(
        {
            pass_all(frames);
            frames.finish();
        },
        std::runtime_error);
    EXPECT_EQ(sink.numbers, up_to(5));
}

TEST(FramesTest, AnErrorOfWritingTheLastFrameIsNotLost) {
    Numbers source(3);
    Written sink(20, 2);
    Frames frames(source, &sink);

    EXPECT_THROW(
        {
            pass_all(frames);
            frames.finish();
        },
        std::runtime_error);
}

// As when the program stops at an error: what was given back is still written, and
// neither thread is waited for in vain.
TEST(FramesTest, WhatWasGivenIsWrittenWhenTheFramesGo) {
    Numbers source(1000);
    Written sink(5);
    {
        Frames frames(source, &sink);
        for (int number = 0; number < 4; ++number) frames.give(frames.take());
        static_cast<void>(frames.take());  // taken and not given back
    }
    EXPECT_EQ(sink.numbers, up_to(4));
}

TEST(FramesTest, AFrameOfAnotherPlaceIsNotAccepted) {
    Numbers source(1);
    Frames frames(source, nullptr);
    const cv::Mat other;

    EXPECT_THROW(frames.give(&other), std::invalid_argument);
}

std::string refusal(double reported) {
    try {
        static_cast<void>(frame_rate(reported, "in.mp4"));
    } catch (const VideoError& error) {
        return error.what();
    }
    return "";
}

TEST(VideoTest, AVideoWithoutAFrameRateIsRefused) {
    const std::string rest = ", so the tracker cannot count time.";
    EXPECT_EQ(refusal(0.0), "in.mp4: the frame rate reads as 0.0" + rest);
    EXPECT_EQ(refusal(-1.0), "in.mp4: the frame rate reads as -1.0" + rest);
    EXPECT_EQ(refusal(std::numeric_limits<double>::quiet_NaN()),
              "in.mp4: the frame rate reads as nan" + rest);
    EXPECT_EQ(refusal(std::numeric_limits<double>::infinity()),
              "in.mp4: the frame rate reads as inf" + rest);
    EXPECT_EQ(frame_rate(29.97, "in.mp4"), 29.97);
}

}  // namespace
