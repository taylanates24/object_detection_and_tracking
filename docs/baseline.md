# Baseline: `v0-legacy`

Metrics of the original code, recorded before the rework. Later numbers must be
measured with the same settings to be comparable.

The `v0-legacy` tag differs from the last commit of 2023 only by one removed,
unused comment line in a config file. The measured code is the same.

## Environment

- CPU: Intel Core i9-13900K, Linux under WSL2 (kernel 6.18.40.1-microsoft-standard-WSL2)
- Python 3.8.20
- numpy 1.23.5, scipy 1.9.3, scikit-learn 0.22.2.post1, opencv-python-headless 4.6.0.66,
  joblib 1.4.2, PyYAML 6.0.3, coverage 7.6.1
- ruff 0.17.8, run with `--isolated`; target version `py312`

## Commands

`<tree>` is a clean export of the tag:

```bash
git archive v0-legacy | tar -x -C <tree>
```

Static metrics and coverage, run inside `<tree>`:

```bash
ruff check --isolated --target-version py312 \
  --select E,F,I,B,UP,SIM,C901,PLR0912,PLR0913,PLR0915 --statistics .
ruff check --isolated --select C901 --config 'lint.mccabe.max-complexity=1' .
ruff check --isolated --select PLR0913 --config 'lint.pylint.max-args=1' .
coverage run --source=. --omit='tests/*' -m unittest discover -s tests
coverage report -i
coverage report --include=tracker.py,process.py,utils.py
```

The longest function is `end_lineno - lineno + 1` from `ast`, docstring included.

Speed, run from the repository root:

```bash
python scripts/bench_tracker.py generate --data detections.npz
python -B scripts/bench_tracker.py run --data detections.npz --repo <tree>
```

## Static metrics and tests

| Metric | Value |
|---|---|
| Longest function | `process_frame`, 64 lines |
| Highest cyclomatic complexity | `process_frame`, 11 |
| Most parameters | `Tracker.__init__`, 13 |
| Ruff findings | 123 (52 of them line length) |
| Coverage, `tracker.py`, `process.py`, `utils.py` | 74% (147 statements, 38 missed) |
| Coverage, all sources without tests | 41% (266 statements, 157 missed) |
| Tests | 7 of 7 pass |

`coverage report -i` warns that it cannot parse `config.py` and `config-3.py`.
Neither is part of the totals.

## Accuracy on synthetic scenes

Measured later than the other numbers, with the code that was added for it.
`inference.process_frame` of the tag runs on the 13 synthetic scenes of
`evaluation/scenes.py`; the scores are those of the boxes it draws. The tracker
settings are those of the tag's `inference.yaml`. The scenes catch regressions, they do
not measure accuracy on real video.

```bash
git archive v0-legacy | tar -x -C <tree>
python -m evaluation.runner --tree <tree> --python <legacy-python>
```

`python` is the Python 3.12 environment of `requirements-dev.txt`, which generates
the scenes and computes the metrics. `<legacy-python>` is the interpreter of the
environment above, which runs the tracker.

| Scenes | HOTA | IDF1 | MOTA |
|---|---|---|---|
| All 13, summed | 64.1 | 66.7 | 71.9 |
| All 13, mean of the scenes | 61.3 | 64.3 | 74.8 |

The tag stops with an error in two scenes, and nothing is counted as reported from
that frame on: `rush` in frame 36 (`IndexError`, more than 30 IDs) and
`invalid_box` in frame 20 (`ValueError`, a box with an infinite edge).

## Tracker speed

**What is timed:** `inference.process_frame` only. There is no detector and no video
decoding, and the detections are synthetic, so this is not the speed of the
pipeline.

- Scenario A: the same 10 objects stay visible for 600 frames.
- Scenario B: 10 lanes, each object replaced by a new one every 50 frames,
  129 objects in 600 frames.
- One CPU core, one thread. Each case: 1 warm-up and 10 repeats, each in a fresh
  process. FPS is frames divided by total `process_frame` time; the table gives the
  median over repeats and the min to max spread. The whole measurement was done twice.

**The B numbers depend on the run length**, because tracks are never removed and the
list keeps growing.

| Scenario | Drawing | Run | Median ms | p95 ms | FPS | FPS min–max | First 100, median ms | Last 100, median ms |
|---|---|---|---|---|---|---|---|---|
| A | off | 1 | 0.320 | 0.385 | 2998 | 2874–3042 |  |  |
| A | off | 2 | 0.317 | 0.377 | 3036 | 2908–3102 |  |  |
| A | on | 1 | 0.438 | 0.518 | 2217 | 2148–2254 |  |  |
| A | on | 2 | 0.446 | 0.523 | 2182 | 2071–2210 |  |  |
| B | off | 1 | 0.519 | 0.739 | 1860 | 1842–1912 | 0.390 | 0.639 |
| B | off | 2 | 0.521 | 0.728 | 1876 | 1840–1901 | 0.388 | 0.633 |
| B | on | 1 | 0.649 | 0.914 | 1508 | 1431–1517 | 0.516 | 0.768 |
| B | on | 2 | 0.648 | 0.924 | 1504 | 1451–1520 | 0.516 | 0.764 |

The median FPS of the two runs differs by at most 1.6%.

Machine state: before each run no other process had used more than 20% of one core
for 2 minutes, and none did during the run (sampled every 5 seconds). The GPU was
idle. Load on the Windows host is not visible from WSL2. The process is pinned to
logical CPU 0; which physical core type that is under WSL2 is unknown.

SHA-256 of the detection arrays (seed 0):

- A: `9aff596ed49a59596d69ed0cc82363266155f05f14d555e045c092c493592b82`
- B: `e7e16fd31f4a824fed8bf609a6f739f0fe6f46393d749364c0fe61822994001e`

## Known bugs that shape these numbers

These are recorded here and not fixed in the tagged code.

1. **Dead tracks are not removed.** `process_frame` only rebinds its local
   `tracker_list`, so the caller's list is never pruned.
2. **Different objects get the same ID.** Every dead track returns its ID to the pool
   again on every frame.
3. **`max_age` does not limit matching.** A dead track can be matched again.

Scenario B, 600 frames. The counts come from a one-off harness that is not part of the
repository. A track is live while `no_losses <= max_age` (`max_age=3`). The second
column is a control: the harness removes dead tracks between frames, with the
tracker source unchanged.

| Count | As tagged | Control |
|---|---|---|
| Objects | 129 | 129 |
| Tracks created | 77 | 129 |
| Tracks in the list at the end | 77 | 10 |
| Live tracks in the last frame | 10 | 10 |
| Frames where live tracks share an ID | 522 (first: frame 45, up to 4 tracks) | 0 |
| Matches that revive a dead track for another object | 65 | 0 |
| Objects that never get a track of their own | 52 | 0 |

So in B the tagged code creates fewer tracks than there are objects: 52 objects take
over the track of an object that left 50 or more frames earlier. The list still grows,
which makes matching work on more tracks as the run goes on. Scenario A has no track
that dies, so these three bugs do not show there.
