// Finds the objects in pictures with a model that runs on a GPU, as
// motkit/detection/cuda_detector.py does, which explains it. One run of the model takes
// a batch of pictures, as many as the engine was built for; Python runs a batch of 1.
// What the GPU does is behind `GpuWork`, so the order of the work is tested without
// one.
#pragma once

#include <cstddef>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "detections.h"
#include "picture.h"
#include "postprocess.h"
#include "resample.h"
#include "stamps.h"

// What a model gave for one picture, in memory of its own.
struct RawOutputs {
    std::vector<float> boxes;   // x1, y1, x2, y2 of every box, in the model input
    std::vector<float> scores;  // of every class of the first box, then the next
};

// The work of a run on the GPU, in the pieces that a `Detector` puts in order. There is
// memory for one batch.
class GpuWork {
public:
    GpuWork() = default;
    GpuWork(const GpuWork&) = delete;
    GpuWork& operator=(const GpuWork&) = delete;
    virtual ~GpuWork() = default;

    virtual Size input_size() const = 0;      // of the model
    virtual std::size_t classes() const = 0;  // scores of a box
    virtual std::size_t batch() const = 0;    // pictures of one run

    // Copies the pictures, 1 to `batch()` of one size, to where the GPU reads them.
    // Nothing may be running. A run always takes `batch()` pictures: where none is
    // given, what was there before is run again.
    virtual void stage(std::span<const Picture> pictures) = 0;
    // Queues all the work on the staged pictures and does not wait.
    virtual void queue() = 0;
    // Makes one piece of what `queue` does for pictures of the staged size, without
    // running it. Throws std::runtime_error if it cannot; `queue` still works then.
    virtual void capture() = 0;
    virtual void launch() = 0;  // queues that piece
    virtual void forget() = 0;  // the piece; nothing may be running

    virtual void wait() = 0;  // until all that was queued is done
    // The outputs of the first `pictures` pictures of the run.
    virtual std::vector<RawOutputs> fetch(std::size_t pictures) = 0;
};

class Detector;

// Finds the objects in one of the pictures that a `Detector` was started on. The
// outputs of a run are taken once: when they are asked for here, or when the detector
// starts on other pictures, whichever is first. An error of the run is thrown every
// time, for all its pictures. It must not be used after its detector is gone.
class Started {
public:
    const RawOutputs& outputs() const { return outputs_.get().at(place_); }
    std::vector<Detection> detect() const;

private:
    friend class Detector;
    using Run = std::shared_future<std::vector<RawOutputs>>;

    Started(const Detector& detector, Run outputs, std::size_t place, Scale scale)
        : detector_(&detector),
          outputs_(std::move(outputs)),
          place_(place),
          scale_(scale) {}

    const Detector* detector_;
    Run outputs_;
    std::size_t place_;  // of the picture in its run
    Scale scale_;
};

class Detector {
public:
    // Without `one_piece` the work of every picture is queued step by step; the outputs
    // are the same. It is for tests and measurements.
    Detector(std::unique_ptr<GpuWork> work, double score_threshold,
             bool one_piece = true);
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;
    ~Detector();

    // From now on notes its stages and whether each run was one piece. `stamps`
    // must outlive this.
    void record_to(Stamps* stamps) { stamps_ = stamps; }

    std::size_t batch() const { return work_->batch(); }

    // Queues one run on 1 to `batch()` pictures of one size and returns what finds the
    // objects in each. The pictures are copied before the call returns, so they may be
    // drawn on after it. The outputs of the run before are taken first; its error is
    // thrown here too.
    std::vector<Started> start(std::span<const Picture> pictures);
    Started start(const Picture& picture) {
        return start(std::span<const Picture>(&picture, 1)).front();
    }

    // Waits until nothing that was started is still running.
    void wait();

    // Whether the last run was one piece.
    bool in_one_piece() const { return captured_; }

private:
    friend class Started;
    void check(std::span<const Picture> pictures) const;
    void prepare_for(const Size& size);
    void capture();
    std::vector<RawOutputs> take(std::size_t pictures);

    std::unique_ptr<GpuWork> work_;
    double score_threshold_;
    Stamps* stamps_ = nullptr;
    bool capturing_;
    bool captured_ = false;     // for pictures of `size_`
    std::optional<Size> size_;  // of the pictures before
    bool running_ = false;      // the outputs of `last_` are not taken yet
    Started::Run last_;
};
