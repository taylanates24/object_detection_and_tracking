// The numbers with which motkit/detection/resize.cu repeats the bilinear resize of
// Pillow, as in motkit/detection/resample.py, which explains them.
#pragma once

#include <vector>

inline constexpr int kPrecisionBits = 22;  // of a weight: 1.0 is 1 << kPrecisionBits

// Which pixels of one side make a pixel of the new side, and how much each.
struct Weights {
    int taps;                  // the length of a row of `weights`
    std::vector<int> bounds;   // for every new pixel: the first one read and how many
    std::vector<int> weights;  // `taps` for every new pixel; 0 past those read
};

Weights weight_table(int size, int new_size);

struct Size {
    int height;
    int width;
};

// Whether Pillow resizes the columns before the rows; the two orders round
// differently.
bool vertical_first(const Size& old_size, const Size& new_size);

// The input value of the model for every value of a pixel, 0 to 255.
std::vector<float> value_table(double divide_by);
