// Prints what a video file says about itself, for the tests.
//
//   video_info path
//
// One line: codec, width, height, number of frames, frame rate, the matrix and the
// range of the colours.

#include <iostream>
#include <span>
#include <string>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/pixdesc.h>
}

namespace {

// A name that FFmpeg gives, or "unknown".
const char* named(const char* name) { return name == nullptr ? "unknown" : name; }

void print(const AVStream& stream) {
    const AVCodecParameters& video = *stream.codecpar;
    std::cout << avcodec_get_name(video.codec_id) << ' ' << video.width << ' '
              << video.height << ' ' << stream.nb_frames << ' '
              << stream.avg_frame_rate.num << '/' << stream.avg_frame_rate.den << ' '
              << named(av_color_space_name(video.color_space)) << ' '
              << named(av_color_range_name(video.color_range)) << '\n';
}

}  // namespace

int main(int count, char** words) {
    const std::span<char*> arguments(words, static_cast<std::size_t>(count));
    if (arguments.size() != 2) {
        std::cerr << "usage: video_info path\n";
        return 2;
    }
    AVFormatContext* container = nullptr;
    if (avformat_open_input(&container, arguments[1], nullptr, nullptr) < 0) {
        std::cerr << arguments[1] << ": cannot be opened\n";
        return 1;
    }
    const bool found = avformat_find_stream_info(container, nullptr) >= 0 &&
                       container->nb_streams == 1;
    if (found) print(*container->streams[0]);
    avformat_close_input(&container);
    return found ? 0 : 1;
}
