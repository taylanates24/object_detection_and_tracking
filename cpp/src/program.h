// Tracks the objects of a video and writes a video with them, as inference.py does.
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "config.h"
#include "detector.h"

struct LoadedDetector {
    std::unique_ptr<Detector> detector;
    std::vector<std::string> class_names;  // the name of every label
};

// Returns the detector of the `detector` section; only this needs a GPU.
using Load = std::function<LoadedDetector(const DetectorConfig&)>;

// Thrown when Ctrl+C was pressed. It is no std::exception: it is not the error of a
// frame, and what was not written yet is left.
struct Interrupted {};

// What the config file does not say; all but the first are for measurements.
struct RunOptions {
    std::optional<std::string> record;  // file that gets the times of the stages
    bool real_time = false;             // frames are taken at the rate of the video
    bool overlap = true;  // the detector starts before the frame before is done
};

// Tracks the objects of the input video and writes the output video.
//
// The detector takes as many frames in one run as its batch, and works on them while
// the frames of the run before are tracked and drawn. Frames are tracked and written in
// their order, and up to an error all frames before it; an error of a run is one of all
// its frames. A batch is not filled at the end of the video, before an error of reading
// and before a frame of another size.
//
// A model takes long to load, so `load` is called after the files are checked. The
// output file is opened only after it, so a model that does not load leaves an older
// output as it is.
void run(const Config& config, const Load& load, const RunOptions& options = {});

// The program: reads the command line and the config file, and runs. Returns the exit
// code. The first argument is its name.
int run_command_line(std::span<char* const> arguments, const Load& load);
