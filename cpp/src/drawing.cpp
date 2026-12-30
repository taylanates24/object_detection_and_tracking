#include "drawing.h"

#include <array>
#include <cmath>
#include <format>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace {

// Distinct colours, as blue, green, red.
const std::array<cv::Scalar, 10> kColors{{{75, 25, 230},
                                          {75, 180, 60},
                                          {25, 225, 255},
                                          {200, 130, 0},
                                          {48, 130, 245},
                                          {180, 30, 145},
                                          {240, 240, 70},
                                          {230, 50, 240},
                                          {60, 245, 210},
                                          {190, 190, 250}}};
constexpr int kFont = cv::FONT_HERSHEY_PLAIN;
constexpr double kScale = 0.8;

// The nearest whole pixel, a half to the even one, as `round` of Python.
int pixel(double edge) {
    const double rounded = std::nearbyint(edge);
    // half of the range of int, so that the text can be moved by a few pixels
    constexpr double kMost = 1 << 30;
    if (!(std::abs(rounded) <= kMost)) {
        throw std::out_of_range("a box is too large to draw");
    }
    return static_cast<int>(rounded);
}

// The box is y1, x1, y2, x2; the text goes inside its upper left corner.
void draw_box(cv::Mat& image, const Box& box, const cv::Scalar& color,
              const std::string& text) {
    const auto [y1, x1, y2, x2] = box;
    const cv::Point corner(pixel(x1), pixel(y1));
    cv::rectangle(image, corner, {pixel(x2), pixel(y2)}, color, 2);
    int baseline = 0;
    const int height = cv::getTextSize(text, kFont, kScale, 1, &baseline).height;
    // one free column after the left line
    const cv::Point origin(corner.x + 3, corner.y + height);
    cv::putText(image, text, origin, kFont, kScale, color, 1, cv::LINE_AA);
}

}  // namespace

std::string caption(std::string_view name, std::int64_t number, double score) {
    return std::format("{} {} {:.2f}", name, number, score);
}

void draw_tracks(cv::Mat& image, std::span<const Track> tracks,
                 std::span<const std::string> class_names) {
    for (const Track& track : tracks) {
        const std::string& name = class_names[static_cast<std::size_t>(track.label)];
        const auto color = static_cast<std::size_t>(track.id) % kColors.size();
        draw_box(image, track.box, kColors.at(color),
                 caption(name, track.id, track.score));
    }
}
