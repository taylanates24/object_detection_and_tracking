#include "motkit/core/kalman.h"

#include <cmath>
#include <cstddef>

namespace motkit::core::kalman {
namespace {

constexpr double kMinSize = 1.0;  // pixels; a predicted box is never lower or thinner
constexpr std::size_t kParts = 4;

// `base ** exponent` as Python computes it. The compiler would turn a constant power
// of 2 into a product, and that rounds some values differently.
double power(double base, double exponent) {
    const volatile double unknown = exponent;
    return std::pow(base, unknown);
}

std::array<double, kParts> centre_and_size(const Box& box) {
    const double height = box[2] - box[0];
    const double width = box[3] - box[1];
    return {box[0] + height / 2, box[1] + width / 2, height, width};
}

}  // namespace

State start(const Box& box, const MotionNoise& noise) {
    return {centre_and_size(box), {}, {1.0, 0.0, power(noise.initial_speed, 2)}};
}

Covariance process_noise(double dt, const MotionNoise& noise) {
    const double intensity = power(noise.acceleration, 2);
    return {
        intensity * power(dt, 3) / 3 + power(noise.drift, 2) * dt,
        intensity * power(dt, 2) / 2,
        intensity * dt,
    };
}

void predict(State& state, double dt, const Covariance& added) {
    for (std::size_t part = 0; part < kParts; ++part) {
        state.position[part] += dt * state.velocity[part];
    }
    for (std::size_t side = 2; side < kParts; ++side) {  // the height and the width
        if (state.position[side] < kMinSize) {
            state.position[side] = kMinSize;
            state.velocity[side] = 0;
        }
    }
    const auto [position, cross, speed] = state.covariance;
    const double moved_cross = cross + dt * speed;
    state.covariance = {
        position + dt * (cross + moved_cross) + added.position,
        moved_cross + added.cross,
        speed + added.speed,
    };
}

void correct(State& state, const Box& box) {
    const auto [position, cross, speed] = state.covariance;
    const double total = position + 1;  // the variance of a measurement is 1
    const double position_gain = position / total;
    const double speed_gain = cross / total;
    const auto measured = centre_and_size(box);
    for (std::size_t part = 0; part < kParts; ++part) {
        const double difference = measured[part] - state.position[part];
        state.position[part] += position_gain * difference;
        state.velocity[part] += speed_gain * difference;
    }
    state.covariance = {
        position - position_gain * position,
        cross - position_gain * cross,
        speed - speed_gain * cross,
    };
}

Box box_of(const State& state) {
    const auto [y, x, height, width] = state.position;
    return {y - height / 2, x - width / 2, y + height / 2, x + width / 2};
}

}  // namespace motkit::core::kalman
