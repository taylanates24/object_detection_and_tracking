#include "gpu/cuda_preprocess.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "gpu/cuda_status.h"
#include "gpu/resize_source.h"

namespace {

std::size_t bytes_of(const Size& size) {
    return static_cast<std::size_t>(size.height) *
           static_cast<std::size_t>(size.width) * 3;
}

}  // namespace

CudaPreprocessor::Buffers::Buffers(const Size& old_size, const Size& new_size,
                                   std::size_t batch)
    : size(old_size),
      staging(batch * bytes_of(old_size)),
      picture(batch * bytes_of(old_size)),
      x(weight_table(old_size.width, new_size.width)),
      y(weight_table(old_size.height, new_size.height)) {
    std::ranges::fill(staging.values(), std::uint8_t{0});
}

CudaPreprocessor::CudaPreprocessor(const ModelSpec& model, std::size_t batch,
                                   cudaStream_t stream, float* destination)
    : input_{model.height, model.width},
      reverse_channels_(model.channels == "rgb"),
      batch_(batch),
      stream_(stream),
      destination_(destination),
      kernel_(kResizeSource, "resize_to_input",
              {"-DPRECISION_BITS=" + std::to_string(kPrecisionBits)}),
      values_(value_table(model.divide_by)) {}

void CudaPreprocessor::stage(std::span<const Picture> pictures) {
    if (pictures.empty() || pictures.size() > batch_) {
        throw std::invalid_argument("more pictures than there is memory for");
    }
    for (const Picture& picture : pictures) check_picture(picture);
    const Size& size = pictures.front().size;
    if (!buffers_ || buffers_->size.height != size.height ||
        buffers_->size.width != size.width) {
        buffers_.reset();  // first, so that there is never memory for two sizes
        buffers_.emplace(size, input_, batch_);
    }
    std::uint8_t* to = buffers_->staging.data();
    for (const Picture& picture : pictures) {
        if (picture.pixels.size() != bytes_of(size)) {
            throw std::invalid_argument("the pictures of a run must have one size");
        }
        to = std::ranges::copy(picture.pixels, to).out;
    }
}

void CudaPreprocessor::queue() const {
    if (!buffers_) throw std::logic_error("no picture was staged");
    const Buffers& now = *buffers_;
    check_cuda(cudaMemcpyAsync(now.picture.data(), now.staging.data(),
                               now.staging.bytes(), cudaMemcpyHostToDevice, stream_));
    const auto count = static_cast<int>(batch_);
    kernel_.launch(stream_, resize_blocks(input_, count), kResizeThreads,
                   resize_arguments({now.picture.data(), count, now.size,
                                     now.x.addresses(), now.y.addresses(), input_,
                                     reverse_channels_, values_.data(), destination_}));
}
