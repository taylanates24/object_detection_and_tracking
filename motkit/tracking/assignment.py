"""One to one assignment with the largest total, with NumPy alone.

Shortest augmenting paths for a rectangular matrix, after D. F. Crouse, "On
implementing 2D rectangular assignment algorithms", IEEE Transactions on Aerospace and
Electronic Systems 52(4), 2016. Written from the paper.

The largest total is the least total of the negated values. Every row of the shorter
side ("worker") is given a column of the longer side ("job"), one worker after the
other; a new worker may move the ones before it to other jobs.

Several assignments can have the largest total, for example when two detections are the
same box. Then the order in which the jobs are looked at decides. It is the one of
`scipy.optimize.linear_sum_assignment`, so both pick the same pairs, and so does the C++
version: from the last job to the first, and the last of the list takes the place of a
settled one.
"""

import numpy as np

NOBODY = -1


class _Solver:
    """Gives every row of a cost matrix a column, with the least total."""

    def __init__(self, cost: np.ndarray) -> None:
        workers, jobs = cost.shape
        self.cost = cost  # at least as many columns as rows
        self.worker_price = np.zeros(workers)  # the dual variables of the paper
        self.job_price = np.zeros(jobs)
        self.job_of = np.full(workers, NOBODY)
        self.worker_of = np.full(jobs, NOBODY)
        self.rounded_up = np.zeros(0, dtype=int)  # jobs with a price above zero

    def solve(self) -> np.ndarray:
        """Return the column of every row."""
        first = self.cost.argmin(axis=1)
        least = self.cost[np.arange(len(first)), first]
        for worker, job in enumerate(first.tolist()):
            if self.worker_of[job] != NOBODY or len(self.rounded_up):
                job = self._free_job_at(worker, least[worker])
            if job == NOBODY:
                self._search(worker)
            else:
                self.worker_price[worker] = least[worker]
                self.job_of[worker], self.worker_of[job] = job, worker
        return self.job_of

    def _free_job_at(self, worker: int, least: float) -> int:
        """Return the first free job with the least cost of the worker, or `NOBODY`.

        With such a job no search is needed, and the result is the one of the search,
        which takes the first free job in a tie. No other job is nearer: a job has a
        price only once it is taken, and the price is never above zero, which makes it
        dearer. Rounding can lift a price a little above zero, so the jobs where it did
        are looked at.
        """
        lifted = self.rounded_up
        if (self.cost[worker, lifted] - self.job_price[lifted] < least).any():
            return NOBODY
        free = (self.cost[worker] == least) & (self.worker_of == NOBODY)
        job = int(free.argmax())
        return job if free[job] else NOBODY

    def _search(self, new_worker: int) -> None:
        """Find the shortest path from the worker to a free job, and assign along it.

        The path goes over jobs that are taken and the workers who have them.
        """
        jobs = len(self.worker_of)
        distance = np.full(jobs, np.inf)
        reached_from = np.full(jobs, NOBODY)
        waiting = np.arange(jobs)[::-1].copy()  # the jobs that are not settled
        settled: list[int] = []
        worker, length = new_worker, 0.0
        while worker != NOBODY:
            left = waiting[: jobs - len(settled)]
            # in this order: another one rounds otherwise, and breaks a tie otherwise
            through = length + self.cost[worker, left]
            through = through - self.worker_price[worker] - self.job_price[left]
            shorter = through < distance[left]
            distance[left[shorter]] = through[shorter]
            reached_from[left[shorter]] = worker
            place = self._nearest(left, distance[left])
            job = int(left[place])
            left[place] = left[-1]
            settled.append(job)
            length = distance[job]
            worker = int(self.worker_of[job])
        self._update_prices(new_worker, np.array(settled), distance)
        self._assign_along_path(new_worker, job, reached_from)

    def _nearest(self, left: np.ndarray, distance: np.ndarray) -> int:
        """Return the place of the nearest job: in a tie the last free one, which ends
        the path, or else the first one."""
        nearest = np.flatnonzero(distance == distance.min())
        free = nearest[self.worker_of[left[nearest]] == NOBODY]
        return int(free[-1] if len(free) else nearest[0])

    def _update_prices(
        self, new_worker: int, settled: np.ndarray, distance: np.ndarray
    ) -> None:
        """Keep every reduced cost at zero or more, and at zero for the pairs.

        The last settled job is the free one, whose price does not change.
        """
        length = distance[settled[-1]]
        taken = settled[:-1]
        shorter = length - distance[taken]
        self.worker_price[new_worker] += length
        self.job_price[taken] -= shorter
        self.worker_price[self.worker_of[taken]] += shorter
        self.rounded_up = np.flatnonzero(self.job_price > 0)

    def _assign_along_path(
        self, new_worker: int, job: int, reached_from: np.ndarray
    ) -> None:
        """Give `job` to the worker it was reached from, that one's old job to the one
        before, and so on back to the new worker."""
        worker = NOBODY
        while worker != new_worker:
            worker = int(reached_from[job])
            self.worker_of[job] = worker
            self.job_of[worker], job = job, int(self.job_of[worker])


def best_assignment(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pair rows with columns so that the sum of the values is the largest one.

    Args:
        values: Finite numbers, (rows, columns).

    Returns the rows, in order, and their columns. There are as many pairs as the
    smaller side is long.
    """
    if not values.size:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    if values.shape[0] <= values.shape[1]:
        columns = _Solver(-values).solve()
        return np.arange(len(columns)), columns
    rows = _Solver(np.negative(values.T, order="C")).solve()
    order = rows.argsort()
    return rows[order], order
