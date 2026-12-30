// Draws tracks into a picture, for the tests.
//
//   draw class_name ...
//
// The standard input holds the height and width of the picture as 32 bit integers, its
// pixels, the number of tracks as a 32 bit integer, and for every track its id and
// label as 64 bit integers and its box and score as doubles. The output is the pixels
// with the tracks.

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "arrays.h"
#include "drawing.h"

namespace {

Track read_track() {
    const auto whole = read_array<std::int64_t>(2);
    const auto real = read_array<double>(5);
    Track track{};
    track.id = whole[0];
    track.label = whole[1];
    track.box = {real[0], real[1], real[2], real[3]};
    track.score = real[4];
    return track;
}

}  // namespace

int main(int count, char** words) try {
    const std::span<char*> arguments(words, static_cast<std::size_t>(count));
    const std::vector<std::string> class_names(arguments.begin() + 1, arguments.end());
    const auto sides = read_array<std::int32_t>(2);
    auto pixels = read_array<std::uint8_t>(static_cast<std::size_t>(sides[0]) *
                                           static_cast<std::size_t>(sides[1]) * 3);
    const auto number = read_array<std::int32_t>(1).front();
    std::vector<Track> tracks(static_cast<std::size_t>(number));
    for (Track& track : tracks) track = read_track();
    cv::Mat image(sides[0], sides[1], CV_8UC3, pixels.data());
    draw_tracks(image, tracks, class_names);
    write_array(pixels);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "draw: " << error.what() << '\n';
    return 1;
}
