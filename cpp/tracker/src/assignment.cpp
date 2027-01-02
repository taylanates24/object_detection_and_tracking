// Shortest augmenting paths for a rectangular matrix, after D. F. Crouse, "On
// implementing 2D rectangular assignment algorithms", IEEE Transactions on Aerospace
// and Electronic Systems 52(4), 2016. Written from the paper.
//
// The largest total is the least total of the negated values. Every row of the shorter
// side ("worker") is given a column of the longer side ("job"), one worker after the
// other; a new worker may move the ones before it to other jobs.
//
// Several assignments can have the largest total, for example when two detections are
// the same box. Then the order in which the jobs are looked at decides. It is the one
// of motkit/tracking/assignment.py and of `scipy.optimize.linear_sum_assignment`: from
// the last job to the first, and the last of the list takes the place of a settled one.

#include "motkit/core/assignment.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <utility>

namespace motkit::core {

namespace {

constexpr std::size_t kNobody = std::numeric_limits<std::size_t>::max();
constexpr double kInfinity = std::numeric_limits<double>::infinity();

class Solver {
public:
    explicit Solver(const Matrix& values)
        : values_(values),
          turned_(values.rows > values.columns),
          workers_(std::min(values.rows, values.columns)),
          jobs_(std::max(values.rows, values.columns)),
          worker_price_(workers_, 0.0),
          job_price_(jobs_, 0.0),
          job_of_(workers_, kNobody),
          worker_of_(jobs_, kNobody),
          distance_(jobs_),
          reached_from_(jobs_),
          settled_(jobs_) {}

    std::vector<Pair> solve() {
        for (std::size_t worker = 0; worker < workers_; ++worker) {
            const std::size_t job = find_path(worker);
            update_prices(worker, distance_[job]);
            assign_along_path(worker, job);
        }
        return pairs();
    }

private:
    double cost(std::size_t worker, std::size_t job) const {
        return turned_ ? -values_(job, worker) : -values_(worker, job);
    }

    // Finds the shortest path from a worker without a job to a job that is free, over
    // jobs that are taken and the workers who have them. Returns the free job.
    std::size_t find_path(std::size_t worker) {
        std::ranges::fill(distance_, kInfinity);
        std::ranges::fill(settled_, false);
        open_.resize(jobs_);
        std::iota(open_.rbegin(), open_.rend(), std::size_t{0});
        double length = 0;
        while (true) {
            reach_from(worker, length);
            const std::size_t job = settle_nearest();
            if (worker_of_[job] == kNobody) return job;
            length = distance_[job];
            worker = worker_of_[job];
        }
    }

    // Shortens the ways to the open jobs with those over this worker.
    void reach_from(std::size_t worker, double length) {
        for (const std::size_t job : open_) {
            const double through =
                length + cost(worker, job) - worker_price_[worker] - job_price_[job];
            if (through < distance_[job]) {
                distance_[job] = through;
                reached_from_[job] = worker;
            }
        }
    }

    // Takes the nearest job from the open ones. In a tie this is the last free one,
    // which ends the path, or else the first one.
    std::size_t settle_nearest() {
        std::size_t best = 0;
        for (std::size_t place = 1; place < open_.size(); ++place) {
            const double here = distance_[open_[place]];
            const double least = distance_[open_[best]];
            const bool is_free = worker_of_[open_[place]] == kNobody;
            if (here < least || (here == least && is_free)) best = place;
        }
        const std::size_t job = open_[best];
        open_[best] = open_.back();
        open_.pop_back();
        settled_[job] = true;
        return job;
    }

    // Keeps every reduced cost at zero or more, and at zero for the pairs.
    void update_prices(std::size_t new_worker, double length) {
        worker_price_[new_worker] += length;
        for (std::size_t job = 0; job < jobs_; ++job) {
            if (!settled_[job]) continue;
            const double shorter = length - distance_[job];
            job_price_[job] -= shorter;
            if (worker_of_[job] != kNobody) worker_price_[worker_of_[job]] += shorter;
        }
    }

    // Gives `job` to the worker it was reached from, that one's old job to the worker
    // before, and so on back to the new worker.
    void assign_along_path(std::size_t new_worker, std::size_t job) {
        std::size_t worker = kNobody;
        while (worker != new_worker) {
            worker = reached_from_[job];
            worker_of_[job] = worker;
            std::swap(job_of_[worker], job);
        }
    }

    std::vector<Pair> pairs() const {
        std::vector<Pair> found;
        found.reserve(workers_);
        for (std::size_t line = 0; line < values_.rows; ++line) {
            const std::size_t other = turned_ ? worker_of_[line] : job_of_[line];
            if (other != kNobody) found.push_back({line, other});
        }
        return found;
    }

    const Matrix& values_;
    const bool turned_;  // the workers are the columns of the matrix
    const std::size_t workers_;
    const std::size_t jobs_;
    std::vector<double> worker_price_;  // the dual variables of the paper
    std::vector<double> job_price_;
    std::vector<std::size_t> job_of_;
    std::vector<std::size_t> worker_of_;
    // of the search for one worker
    std::vector<double> distance_;
    std::vector<std::size_t> reached_from_;
    std::vector<char> settled_;
    std::vector<std::size_t> open_;  // the jobs that are not settled
};

}  // namespace

std::vector<Pair> best_assignment(const Matrix& values) {
    return Solver(values).solve();
}

}  // namespace motkit::core
