// Finds the objects in one picture after the other with a model that runs on a GPU, as
// detection/cuda_detector.py does, which explains it. What the GPU does is behind
// `GpuWork`, so the order of the work is tested without one.
#pragma once

#include <future>
#include <memory>
#include <optional>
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

// The work of a picture on the GPU, in the pieces that a `Detector` puts in order.
// There is memory for one picture.
class GpuWork {
public:
    GpuWork() = default;
    GpuWork(const GpuWork&) = delete;
    GpuWork& operator=(const GpuWork&) = delete;
    virtual ~GpuWork() = default;

    virtual Size input_size() const = 0;      // of the model
    virtual std::size_t classes() const = 0;  // scores of a box

    // Copies the picture to where the GPU reads it. Nothing may be running.
    virtual void stage(const Picture& picture) = 0;
    // Queues all the work on the staged picture and does not wait.
    virtual void queue() = 0;
    // Makes one piece of what `queue` does for pictures of the staged size, without
    // running it. Throws std::runtime_error if it cannot; `queue` still works then.
    virtual void capture() = 0;
    virtual void launch() = 0;  // queues that piece
    virtual void forget() = 0;  // the piece; nothing may be running

    virtual void wait() = 0;  // until all that was queued is done
    virtual RawOutputs fetch() = 0;
};

class Detector;

// Finds the objects in the picture that a `Detector` was started on. The outputs of the
// model are taken once: when they are asked for here, or when the detector starts on
// another picture, whichever is first. An error of the run is thrown every time. It
// must not be used after its detector is gone.
class Started {
public:
    const RawOutputs& outputs() const { return outputs_.get(); }
    std::vector<Detection> detect() const;

private:
    friend class Detector;
    Started(const Detector& detector, std::shared_future<RawOutputs> outputs,
            Scale scale)
        : detector_(&detector), outputs_(std::move(outputs)), scale_(scale) {}

    const Detector* detector_;
    std::shared_future<RawOutputs> outputs_;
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

    // Queues the work on a picture. The picture is copied before the call returns, so
    // it may be drawn on after it. The outputs of the picture before are taken first;
    // an error of its run is thrown here too.
    Started start(const Picture& picture);

    // Waits until nothing that was started is still running.
    void wait();

    // Whether the last picture was run in one piece.
    bool in_one_piece() const { return captured_; }

private:
    friend class Started;
    void prepare_for(const Size& size);
    void capture();
    RawOutputs take();

    std::unique_ptr<GpuWork> work_;
    double score_threshold_;
    Stamps* stamps_ = nullptr;
    bool capturing_;
    bool captured_ = false;     // for pictures of `size_`
    std::optional<Size> size_;  // of the picture before
    bool running_ = false;      // the outputs of `last_` are not taken yet
    std::shared_future<RawOutputs> last_;
};
