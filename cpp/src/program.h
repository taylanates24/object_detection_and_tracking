// Tracks the objects of a video and writes a video with them, as inference.py does.
#pragma once

#include <functional>
#include <memory>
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

// Tracks the objects of the input video and writes the output video.
//
// The detector works on a frame while the one before it is tracked and drawn. Frames
// are tracked and written in their order, and up to an error all frames before it.
//
// A model takes long to load, so `load` is called after the files are checked. The
// output file is opened only after it, so a model that does not load leaves an older
// output as it is.
void run(const Config& config, const Load& load);

// The program: reads the command line and the config file, and runs. Returns the exit
// code. The first argument is its name.
int run_command_line(std::span<char* const> arguments, const Load& load);
