#include "nvenc_video.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace {

// Bits for a pixel of a frame, as cv::VideoWriter gives H.264 when it is not told.
constexpr double kBitsPerPixel = 0.5;

struct Free {
    void operator()(AVFormatContext* container) const {
        avio_closep(&container->pb);
        avformat_free_context(container);
    }
    void operator()(AVCodecContext* encoder) const { avcodec_free_context(&encoder); }
    void operator()(AVFrame* frame) const { av_frame_free(&frame); }
    void operator()(AVPacket* packet) const { av_packet_free(&packet); }
    void operator()(SwsContext* scaler) const { sws_freeContext(scaler); }
};

template <typename Type>
using Owned = std::unique_ptr<Type, Free>;

std::string text_of(int error) {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
    av_strerror(error, text.data(), text.size());
    return text.data();
}

// Stops with a VideoError if a call of FFmpeg gave an error.
void check(int result, const std::string& path, const char* doing) {
    if (result < 0) {
        throw VideoError(path + ": " + doing + " failed: " + text_of(result) + ".");
    }
}

Owned<AVFormatContext> container_of(const std::string& path) {
    AVFormatContext* container = nullptr;
    avformat_alloc_output_context2(&container, nullptr, nullptr, path.c_str());
    if (container == nullptr) {
        throw VideoError(path + ": cannot be written as a video. Is it an .mp4?");
    }
    return Owned<AVFormatContext>(container);
}

// An NVENC encoder that takes frames of the input as `write` converts them.
Owned<AVCodecContext> encoder_of(const std::string& path, const InputVideo& input,
                                 bool header_apart) {
    const AVCodec* codec = avcodec_find_encoder_by_name("h264_nvenc");
    if (codec == nullptr) {
        throw VideoError(path + ": NVENC cannot be opened: this FFmpeg was built " +
                         "without it. Build it with cpp/libraries.sh.");
    }
    Owned<AVCodecContext> encoder(avcodec_alloc_context3(codec));
    encoder->width = input.size().width & ~1;
    encoder->height = input.size().height & ~1;
    encoder->framerate = av_d2q(input.fps(), 100000);
    encoder->time_base = av_inv_q(encoder->framerate);
    encoder->pix_fmt = AV_PIX_FMT_YUV420P;
    encoder->bit_rate =
        std::llround(kBitsPerPixel * encoder->width * encoder->height * input.fps());
    // The colours are converted with BT.601, as for mp4v; a player takes an HD video
    // that does not say so for BT.709.
    encoder->colorspace = AVCOL_SPC_SMPTE170M;
    encoder->color_range = AVCOL_RANGE_MPEG;
    if (header_apart) encoder->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    av_opt_set(encoder->priv_data, "preset", "p4", 0);
    av_opt_set(encoder->priv_data, "rc", "vbr", 0);
    const int opened = avcodec_open2(encoder.get(), codec, nullptr);
    if (opened < 0) {
        throw VideoError(path + ": NVENC cannot be opened: " + text_of(opened) +
                         ". Set save_video_encoder: mp4v to write without it.");
    }
    return encoder;
}

}  // namespace

struct NvencVideo::State {
    std::string path;
    Owned<AVFormatContext> container;
    Owned<AVCodecContext> encoder;
    Owned<SwsContext> scaler;
    Owned<AVFrame> picture;
    Owned<AVPacket> packet;
    AVStream* stream = nullptr;  // of the container
    std::int64_t frames = 0;
    bool closed = false;

    // Makes what a frame is converted into.
    void prepare_conversion();
    // Opens the file and writes what comes before the frames.
    void open_file();
    // Gives the encoder a frame, or none at the end, and writes what it has ready.
    void encode(const AVFrame* frame);
    // Writes what the encoder still holds and ends the file, once.
    void end();
};

void NvencVideo::State::prepare_conversion() {
    const int width = encoder->width;
    const int height = encoder->height;
    // The conversion of cv::VideoWriter, so NVENC gets the pixels that mp4v gets.
    scaler.reset(sws_getContext(width, height, AV_PIX_FMT_BGR24, width, height,
                                encoder->pix_fmt, SWS_BICUBIC, nullptr, nullptr,
                                nullptr));
    picture.reset(av_frame_alloc());
    packet.reset(av_packet_alloc());
    if (!scaler || !picture || !packet) throw VideoError(path + ": out of memory.");
    picture->format = encoder->pix_fmt;
    picture->width = width;
    picture->height = height;
    check(av_frame_get_buffer(picture.get(), 0), path, "the memory of a frame");
}

void NvencVideo::State::open_file() {
    stream = avformat_new_stream(container.get(), nullptr);
    if (stream == nullptr) throw VideoError(path + ": out of memory.");
    check(avcodec_parameters_from_context(stream->codecpar, encoder.get()), path,
          "describing the video");
    stream->time_base = encoder->time_base;
    stream->avg_frame_rate = encoder->framerate;
    check(avio_open(&container->pb, path.c_str(), AVIO_FLAG_WRITE), path,
          "opening the file");
    check(avformat_write_header(container.get(), nullptr), path, "writing the header");
}

void NvencVideo::State::encode(const AVFrame* frame) {
    check(avcodec_send_frame(encoder.get(), frame), path, "encoding");
    while (true) {
        const int got = avcodec_receive_packet(encoder.get(), packet.get());
        if (got == AVERROR(EAGAIN) || got == AVERROR_EOF) return;
        check(got, path, "encoding");
        packet->duration = 1;  // the last frame is shown as long as the others
        av_packet_rescale_ts(packet.get(), encoder->time_base, stream->time_base);
        packet->stream_index = stream->index;
        check(av_interleaved_write_frame(container.get(), packet.get()), path,
              "writing");
    }
}

void NvencVideo::State::end() {
    if (closed) return;
    closed = true;
    encode(nullptr);
    check(av_write_trailer(container.get()), path, "ending the file");
    check(avio_closep(&container->pb), path, "ending the file");
}

NvencVideo::NvencVideo(const std::string& path, const InputVideo& input)
    : state_(std::make_unique<State>()) {
    state_->path = path;
    state_->container = container_of(path);
    const bool header_apart =
        (state_->container->oformat->flags & AVFMT_GLOBALHEADER) != 0;
    state_->encoder = encoder_of(path, input, header_apart);
    state_->prepare_conversion();
    state_->open_file();
}

NvencVideo::~NvencVideo() {
    // After an error, the frames that were written are kept.
    try {
        state_->end();
    } catch (const std::exception& error) {
        std::cerr << "WARNING: " << error.what() << '\n';
    }
}

void NvencVideo::write(const cv::Mat& frame) {
    State& state = *state_;
    if (frame.cols < state.encoder->width || frame.rows < state.encoder->height) {
        throw VideoError(state.path + ": a frame is smaller than the video.");
    }
    check(av_frame_make_writable(state.picture.get()), state.path,
          "the memory of a frame");
    const std::array<const std::uint8_t*, 1> pixels{frame.data};
    const std::array<int, 1> step{static_cast<int>(frame.step)};
    sws_scale(state.scaler.get(), pixels.data(), step.data(), 0, state.encoder->height,
              state.picture->data, state.picture->linesize);
    state.picture->pts = state.frames++;
    state.encode(state.picture.get());
}

void NvencVideo::close() { state_->end(); }
