// The constant velocity Kalman filter of motkit/tracking/kalman.py, which explains it.
//
// The sums are made in the same order as there, so that the two give the same bits.
#pragma once

#include <array>

#include "motkit/core/detections.h"

namespace motkit::core::kalman {

// What can change between two frames; time in seconds. See `MotionNoise` in Python.
struct MotionNoise {
    double drift = 3.4;           // random walk of the position, per second ** 0.5
    double acceleration = 14.0;   // white acceleration, per second ** 1.5
    double initial_speed = 30.0;  // spread of the unknown velocity, per second
};

// The covariance of one part of a box and its velocity. It is the same for all four
// parts, in units of the measurement variance.
struct Covariance {
    double position;
    double cross;
    double speed;
};

struct State {
    std::array<double, 4> position;  // centre y, centre x, height, width
    std::array<double, 4> velocity;
    Covariance covariance;
};

// The state of a box seen for the first time, with unknown velocity.
State start(const Box& box, const MotionNoise& noise);

// What can change within dt; the same for every state.
Covariance process_noise(double dt, const MotionNoise& noise);

// Moves the state dt seconds ahead; `added` is `process_noise(dt, ...)`.
void predict(State& state, double dt, const Covariance& added);

// Updates the state with the box detected for it.
void correct(State& state, const Box& box);

Box box_of(const State& state);

}  // namespace motkit::core::kalman
