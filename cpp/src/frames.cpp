#include "frames.h"

#include <stdexcept>

Frames::Frames(FrameSource& source, FrameSink* sink, std::size_t batch)
    : slots_(slots_for(batch)), read_(batch), writes_(sink != nullptr) {
    for (std::size_t slot = 0; slot < slots_.size(); ++slot) free_.push(slot);
    if (sink != nullptr) writer_ = std::thread([this, sink] { write_all(*sink); });
    try {
        reader_ = std::thread([this, &source] { read_all(source); });
    } catch (...) {  // the writer must not be left waiting
        to_write_.close();
        if (writer_.joinable()) writer_.join();
        throw;
    }
}

Frames::~Frames() {
    free_.discard();  // the reader ends after the frame that it is on,
    read_.discard();  // also if it waits for room for it
    to_write_.close();
    if (writer_.joinable()) writer_.join();
    reader_.join();
}

cv::Mat* Frames::take() {
    const auto slot = read_.pop();
    if (write_failed_) std::rethrow_exception(write_error_);
    if (slot) return &slots_.at(*slot);
    if (read_error_) std::rethrow_exception(read_error_);
    return nullptr;
}

void Frames::give(const cv::Mat* frame) {
    for (std::size_t slot = 0; slot < slots_.size(); ++slot) {
        if (&slots_.at(slot) != frame) continue;
        (writes_ ? to_write_ : free_).push(slot);
        return;
    }
    throw std::invalid_argument("this frame was not taken from here");
}

void Frames::finish() {
    to_write_.close();
    if (writer_.joinable()) writer_.join();
    if (write_failed_) std::rethrow_exception(write_error_);
}

void Frames::read_all(FrameSource& source) {
    try {
        while (const auto slot = free_.pop()) {
            if (!source.read(slots_.at(*slot))) break;
            read_.push(*slot);
        }
    } catch (...) {
        read_error_ = std::current_exception();
    }
    read_.close();
}

void Frames::write_all(FrameSink& sink) {
    try {
        while (const auto slot = to_write_.pop()) {
            sink.write(slots_.at(*slot));
            free_.push(*slot);
        }
    } catch (...) {
        write_error_ = std::current_exception();
        write_failed_ = true;
        to_write_.discard();  // nothing waits to give a frame
        free_.close();  // the reader ends, which wakes up whoever waits for a frame
    }
}
