// From the outputs of a model to detections, as in motkit/detection/postprocess.py, for
// a model that gives no duplicate boxes: there is no suppression here.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "detections.h"

// By how much the width and the height of an image were changed.
struct Scale {
    double x;
    double y;
};

// What a model returns for one image.
struct Outputs {
    std::span<const float> boxes;   // x1, y1, x2, y2 of every box, in its input
    std::span<const float> scores;  // of every class of the first box, then the next
    std::size_t classes;
};

// One detection for every box whose best score is above the threshold, in the pixels
// of the image, ordered by label and then by score. A score that is not a number is
// passed on, so that the tracker counts it as a dropped detection.
std::vector<Detection> postprocess(const Outputs& outputs, const Scale& scale,
                                   double score_threshold);
