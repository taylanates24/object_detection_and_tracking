// The input of a model from pictures of one size, on the GPU: the bilinear resize of
// Pillow, the order of the channels, the planes and the values of the pixels, as
// motkit/detection/preprocess.py makes them on the CPU. One thread makes one pixel of one
// picture of the input. The weights are integers, see motkit/detection/resample.py, so
// the sums are the same in any order and no rounding of the GPU takes part.
//
// motkit/detection/cuda_preprocess.py compiles this with NVRTC and defines PRECISION_BITS.

#define HALF (1 << (PRECISION_BITS - 1))
#define CHANNELS 3

// How the pixels of one side of the picture make those of the new side.
struct Side {
    const int* bounds;   // for every new pixel: the first old one and how many
    const int* weights;  // `taps` for every new pixel
    int taps;
    long long step;      // bytes from one old pixel to the next
};

// The old pixels that make one new pixel of one side.
struct Window {
    long long offset;  // of the first one, in bytes
    long long step;
    int count;
    const int* weights;
};

__device__ Window window(const Side& side, int index) {
    return {side.bounds[2 * index] * side.step, side.step, side.bounds[2 * index + 1],
            side.weights + (long long)index * side.taps};
}

// A sum of weighted pixels as a pixel; neither the sum nor a weight is negative.
__device__ int to_pixel(int sum) {
    return min(sum >> PRECISION_BITS, 255);
}

extern "C" __global__ void resize_to_input(
    const unsigned char* __restrict__ pictures,  // (count, height, width, 3)
    int count, int height, int width,
    const int* __restrict__ bounds_x, const int* __restrict__ weights_x, int taps_x,
    const int* __restrict__ bounds_y, const int* __restrict__ weights_y, int taps_y,
    int new_height, int new_width,
    int vertical_first,    // the columns are resized first, then the rows
    int reverse_channels,  // the planes are in the other order than the picture
    const float* __restrict__ values,  // the value of the model for a pixel
    float* __restrict__ planes)        // (count, 3, new_height, new_width)
{
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixels = new_height * new_width;
    if (thread >= count * pixels) return;
    const int picture = thread / pixels;
    const int pixel = thread % pixels;
    const unsigned char* source = pictures + (long long)picture * height * width * CHANNELS;
    float* target = planes + (long long)picture * CHANNELS * pixels;

    const Side across = {bounds_x, weights_x, taps_x, CHANNELS};
    const Side down = {bounds_y, weights_y, taps_y, (long long)CHANNELS * width};
    const Window x = window(across, pixel % new_width);
    const Window y = window(down, pixel / new_width);
    // The side that is resized first is the inner sum; its result is rounded to a
    // pixel before the outer sum, as between the two passes of Pillow.
    const Window inner = vertical_first ? y : x;
    const Window outer = vertical_first ? x : y;

    for (int channel = 0; channel < CHANNELS; ++channel) {
        const unsigned char* start = source + inner.offset + outer.offset + channel;
        int total = HALF;
        for (int j = 0; j < outer.count; ++j) {
            const unsigned char* line = start + j * outer.step;
            int sum = HALF;
            for (int i = 0; i < inner.count; ++i) {
                sum += line[i * inner.step] * inner.weights[i];
            }
            total += to_pixel(sum) * outer.weights[j];
        }
        const int plane = reverse_channels ? CHANNELS - 1 - channel : channel;
        target[(long long)plane * pixels + pixel] = values[to_pixel(total)];
    }
}
