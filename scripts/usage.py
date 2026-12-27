"""Watch what a command uses while it runs: memory, CPU and GPU (Linux).

The command runs as a child process and is read from the outside, so it can be any
program, in any language. Every `PERIOD` seconds its memory and CPU time are read from
/proc, and the CPU time of the whole machine from /proc/stat. A process of nvidia-smi
gives the numbers of the GPU. Times are those of `time.perf_counter`, the monotonic
clock that all processes of a machine share.
"""

import os
import subprocess
import threading
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import IO, Any, NamedTuple

import numpy as np

PERIOD = 0.2  # seconds between two samples
PSS_EVERY = 5  # samples; reading the proportional set size costs more
TICKS = os.sysconf("SC_CLK_TCK")
GPU_FIELDS = {  # of nvidia-smi, under the names the numbers are written with
    "used_mib": "memory.used",
    "busy_percent": "utilization.gpu",
    "sm_mhz": "clocks.sm",
    "memory_mhz": "clocks.mem",
    "power_w": "power.draw",
    "temperature_c": "temperature.gpu",
}
GPU_COMMAND = [
    "nvidia-smi",
    "--id=0",
    "--format=csv,noheader,nounits",
    "--query-gpu=" + ",".join(GPU_FIELDS.values()),
    f"--loop-ms={int(1000 * PERIOD)}",
]


class Sample(NamedTuple):
    """The command and the machine at one time."""

    time: float
    cpu_s: float  # CPU time of the command, all its threads
    machine_s: float  # busy time of all CPUs of the machine
    rss_mib: float  # memory the command holds
    peak_mib: float  # the most it has held, as the kernel counts it
    pss_mib: float  # shared pages counted in parts; nan when it was not read


class Watched(NamedTuple):
    """What one run of a command used."""

    returncode: int
    samples: list[Sample]
    gpu: list[tuple[float, list[float]]]  # time and the numbers of GPU_FIELDS


def cpu_seconds(pid: int | str) -> float:
    """Return the CPU time that a process and its threads have used."""
    text = Path(f"/proc/{pid}/stat").read_text()
    fields = text.rsplit(")", 1)[1].split()  # the name before may hold spaces
    return (int(fields[11]) + int(fields[12])) / TICKS  # user and system time


def machine_seconds() -> float:
    """Return the busy time of all CPUs since the machine started."""
    fields = Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]
    user, nice, system, _idle, _iowait, irq, softirq, steal = map(int, fields[:8])
    return (user + nice + system + irq + softirq + steal) / TICKS


def _kib(path: str, key: str) -> float:
    """Return a number of a /proc file that is given in KiB, as MiB."""
    for line in Path(path).read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1024
    raise ProcessLookupError(f"{path} has no {key}")  # the process is ending


def _sample(pid: int, with_pss: bool) -> Sample:
    status = f"/proc/{pid}/status"
    pss = _kib(f"/proc/{pid}/smaps_rollup", "Pss") if with_pss else np.nan
    return Sample(
        time.perf_counter(),
        cpu_seconds(pid),
        machine_seconds(),
        _kib(status, "VmRSS"),
        _kib(status, "VmHWM"),
        pss,
    )


def _read_gpu(stream: IO[str], rows: list[tuple[float, list[float]]]) -> None:
    """Stamp every row of nvidia-smi with the time it arrives."""
    for line in stream:
        values = line.strip().split(", ")
        if len(values) == len(GPU_FIELDS):
            rows.append((time.perf_counter(), [float(value) for value in values]))


def watch(command: Sequence[str], log: Path) -> Watched:
    """Run `command` to its end and sample it; its output goes to the file `log`."""
    rows: list[tuple[float, list[float]]] = []
    gpu = subprocess.Popen(GPU_COMMAND, stdout=subprocess.PIPE, text=True)
    assert gpu.stdout is not None
    reader = threading.Thread(target=_read_gpu, args=(gpu.stdout, rows))
    reader.start()
    samples: list[Sample] = []
    try:
        with log.open("w") as output:
            child = subprocess.Popen(command, stdout=output, stderr=output)
            try:
                count = 0
                while child.poll() is None:
                    # it may end between two reads
                    with suppress(OSError, ProcessLookupError):
                        samples.append(_sample(child.pid, count % PSS_EVERY == 0))
                    count += 1
                    time.sleep(PERIOD)
            finally:
                child.kill()  # still running only if the watching was stopped
                child.wait()
    finally:
        gpu.terminate()
        gpu.wait()
        reader.join()
    return Watched(child.returncode, samples, rows)


def _cores(times: np.ndarray, seconds: np.ndarray, start: float, end: float) -> float:
    """Return the CPUs that were busy on average between two times."""
    used = np.interp([start, end], times, seconds)
    return float((used[1] - used[0]) / (end - start))


def _spread(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(values.min()),
        "median": float(np.median(values)),
        "max": float(values.max()),
    }


def _processor(samples: list[Sample], start: float, end: float) -> dict[str, float]:
    """CPU of the command in percent, 100 being one CPU, and of everything else."""
    times = np.array([one.time for one in samples])
    own = np.array([one.cpu_s for one in samples])
    other = np.array([one.machine_s - one.cpu_s for one in samples])
    rates = 100 * np.diff(own) / np.diff(times)
    inside = rates[(times[:-1] >= start) & (times[1:] <= end)]
    mean = 100 * _cores(times, own, start, end)
    return {
        "cpu_mean_percent": mean,
        "cpu_peak_percent": float(inside.max()) if inside.size else mean,
        "other_cpu_cores": _cores(times, other, start, end),
    }


def _memory(samples: list[Sample], start: float, end: float) -> dict[str, float]:
    inside = [one for one in samples if start <= one.time <= end]
    pss = [one.pss_mib for one in samples if not np.isnan(one.pss_mib)]
    return {
        "ram_peak_mib": max(one.peak_mib for one in samples),
        "ram_window_mib": max((one.rss_mib for one in inside), default=np.nan),
        "pss_peak_mib": max(pss, default=np.nan),
    }


def _graphics(
    rows: list[tuple[float, list[float]]], start: float, end: float, before: float
) -> dict[str, Any]:
    """The GPU between two times; `before` is the memory in use without the command."""
    if not rows:
        return {}
    table = np.array([values for _, values in rows])
    inside = table[[start <= at <= end for at, _ in rows]]
    columns = dict(zip(GPU_FIELDS, table.T, strict=True))
    result: dict[str, Any] = {}
    result["vram_peak_mib"] = float(columns["used_mib"].max() - before)
    if len(inside):
        window = dict(zip(GPU_FIELDS, inside.T, strict=True))
        result["gpu_busy_mean_percent"] = float(window["busy_percent"].mean())
        result["gpu_busy_peak_percent"] = float(window["busy_percent"].max())
        result["sm_mhz"] = _spread(window["sm_mhz"])
        result["memory_mhz"] = _spread(window["memory_mhz"])
        result["power_mean_w"] = float(window["power_w"].mean())
        result["temperature_max_c"] = float(window["temperature_c"].max())
    return result


def summarize(
    watched: Watched, start: float, end: float, before_mib: float
) -> dict[str, Any]:
    """Sum up a run.

    Args:
        watched: The samples of the run.
        start: Of the part whose means and peaks are asked for.
        end: Of that part.
        before_mib: GPU memory in use before the command was started.

    Returns:
        `window`: the part between `start` and `end`; `run`: the whole run.
    """
    samples = watched.samples
    if len(samples) < 2:
        raise SystemExit("The command ran too short to be watched.")
    first, last = samples[0].time, samples[-1].time
    parts = {"window": (start, end), "run": (first, last)}
    return {
        name: {
            **_processor(samples, a, b),
            **_memory(samples, a, b),
            **_graphics(watched.gpu, a, b, before_mib),
        }
        for name, (a, b) in parts.items()
    }
