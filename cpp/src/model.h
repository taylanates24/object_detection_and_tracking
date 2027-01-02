// Reads and checks the definition file of a detection model, as
// motkit/detection/model.py does. The files are in models/.
#pragma once

#include <optional>
#include <string>
#include <vector>

struct ModelSpec {
    std::vector<std::string> classes;  // the name of every label, as the scores
    int height;                        // of the model input, pixels
    int width;
    std::string resize;             // "letterbox": keep the shape and pad; "stretch"
    std::optional<int> pad_value;   // of a letterbox
    std::string channels;           // "bgr" or "rgb"
    double divide_by;               // pixel values from 0 to 255 are divided by this
    std::optional<double> nms_iou;  // none: the model gives no duplicate boxes
    std::string resampling;         // "cv2" or "pil": whose bilinear resize is used
};

// Stops with a ConfigError.
ModelSpec read_model(const std::string& path);

// Stops unless this program can run the model: the resize of Pillow to the whole input
// and no suppression of duplicate boxes. inference.py runs the others.
void check_supported(const ModelSpec& model, const std::string& path);
