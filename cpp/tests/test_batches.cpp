#include <gtest/gtest.h>

#include <cstddef>
#include <deque>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <vector>

#include "batches.h"

namespace {

// Gives frames of the given widths, one after the other, and then fails once if asked
// to.
class Video {
public:
    Video(const std::vector<int>& widths, bool fails) : fails_(fails) {
        for (const int width : widths) frames_.emplace_back(2, width, CV_8UC3);
    }

    cv::Mat* take() {
        if (next_ < frames_.size()) return &frames_[next_++];
        if (!fails_) return nullptr;
        fails_ = false;  // the error is given once, so it is lost if it is not kept
        throw std::runtime_error("cannot read");
    }

    // The numbers of the frames of a batch.
    std::vector<std::size_t> numbers(const std::vector<cv::Mat*>& batch) const {
        std::vector<std::size_t> numbers;
        numbers.reserve(batch.size());
        for (const cv::Mat* frame : batch) {
            std::size_t number = 0;
            while (&frames_[number] != frame) ++number;
            numbers.push_back(number);
        }
        return numbers;
    }

private:
    std::deque<cv::Mat> frames_;
    std::size_t next_ = 0;
    bool fails_;
};

using Numbers = std::vector<std::size_t>;

// The batches of a video up to the first empty one.
std::vector<Numbers> all_batches(Video& video, std::size_t size) {
    Batches batches([&video] { return video.take(); }, size);
    std::vector<Numbers> all;
    for (auto batch = batches.next(); !batch.empty(); batch = batches.next()) {
        all.push_back(video.numbers(batch));
    }
    return all;
}

TEST(BatchesTest, EveryFrameIsInOneBatchAndTheLastOneMayBeShort) {
    Video video({4, 4, 4, 4, 4}, false);

    EXPECT_EQ(all_batches(video, 2), (std::vector<Numbers>{{0, 1}, {2, 3}, {4}}));
}

TEST(BatchesTest, ABatchOfOneTakesFrameAfterFrame) {
    Video video({4, 6}, false);

    EXPECT_EQ(all_batches(video, 1), (std::vector<Numbers>{{0}, {1}}));
}

TEST(BatchesTest, AVideoWithoutFramesHasNoBatch) {
    Video video({}, false);

    EXPECT_EQ(all_batches(video, 4), std::vector<Numbers>{});
}

TEST(BatchesTest, AFrameOfAnotherSizeBeginsTheNextBatch) {
    Video video({4, 4, 6, 6, 6, 6, 4}, false);

    EXPECT_EQ(all_batches(video, 3),
              (std::vector<Numbers>{{0, 1}, {2, 3, 4}, {5}, {6}}));
}

TEST(BatchesTest, AnErrorComesAfterTheFramesBeforeIt) {
    Video video({4, 4, 4}, true);
    Batches batches([&video] { return video.take(); }, 2);

    EXPECT_EQ(video.numbers(batches.next()), (Numbers{0, 1}));
    EXPECT_EQ(video.numbers(batches.next()), (Numbers{2}));
    EXPECT_THROW(static_cast<void>(batches.next()), std::runtime_error);
}

TEST(BatchesTest, AnErrorBeforeTheFirstFrameOfABatchComesAtOnce) {
    Video video({4, 4}, true);
    Batches batches([&video] { return video.take(); }, 2);

    EXPECT_EQ(video.numbers(batches.next()), (Numbers{0, 1}));
    EXPECT_THROW(static_cast<void>(batches.next()), std::runtime_error);
}

}  // namespace
