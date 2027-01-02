// Follows two boxes over twelve frames and prints the tracks of every frame.
//
// One box moves right all the time. The other moves left, is missed by the detector
// on frames 5 and 6, and the detector does not run on frame 8.

#include <motkit/tracker.h>

#include <cstdio>
#include <vector>

namespace {

constexpr int kFrames = 12;

std::vector<motkit::Detection> detect(int frame) {
    const double moved = 6.0 * frame;
    std::vector<motkit::Detection> found{
        {.box = {100 + moved, 100, 160 + moved, 180}, .score = 0.9, .label = 2}};
    if (frame != 5 && frame != 6) {
        found.push_back(
            {.box = {400 - moved, 300, 450 - moved, 420}, .score = 0.8, .label = 0});
    }
    return found;
}

}  // namespace

int main() {
    motkit::Tracker tracker(30);  // frames per second
    for (int frame = 0; frame < kFrames; ++frame) {
        const std::vector<motkit::Track> tracks =
            frame == 8 ? tracker.skip() : tracker.update(detect(frame));
        for (const motkit::Track& track : tracks) {
            std::printf("frame %d: id %lld at %.1f %.1f %.1f %.1f%s\n", frame,
                        static_cast<long long>(track.id), track.box[0], track.box[1],
                        track.box[2], track.box[3], track.lost ? ", lost" : "");
        }
    }
}
