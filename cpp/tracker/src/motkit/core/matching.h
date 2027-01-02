// Which detection belongs to which track, as in motkit/tracking/matching.py.
#pragma once

#include <vector>

#include "motkit/core/assignment.h"
#include "motkit/core/detections.h"

namespace motkit::core {

// The overlap of two boxes; 0 if neither has an area.
double iou(const Box& first, const Box& second);

// Pairs track boxes (rows) with detections (columns): the largest total IoU, without
// the pairs under the threshold. A box is in one pair at most.
std::vector<Pair> match(const std::vector<Box>& tracks,
                        const std::vector<Detection>& detections, double threshold);

}  // namespace motkit::core
