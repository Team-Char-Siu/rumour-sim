# Rumour simulation - Team Char Siu

<p align="center">
  <a href="https://www.python.org/">
    <img src="https://thumb.wikimedia.org/wikipedia/commons/thumb/0/0a/Python.svg/1280px-Python.svg.png" alt="Python logo" width="160">
  </a>
</p>

Mobile-agent rumour model. Python, NumPy, SciPy, Numba, Arcade.
Serial and parallel versions; the parallel run gives identical results. See [Benchmarks](#benchmarks).

## Setup

Requires Python 3.11 or newer.

```powershell
python -m pip install -r requirements.txt
python -m pip install --no-deps arcade
```

Arcade is installed separately in the current dependency workflow. Versions are
not fully pinned; record the environment when comparing runs.

`requirements.txt` also installs `numba`, which is only needed for the parallel
version. The serial model does not import it.

## Team

| Member                | Contributions                                                                                                                                                                                                                                                                                                                                             |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Linkhoge              | Project setup and repository workflow. Base model: agents, groups, rumour and correction transmission, friendship and avoidance rules. Viewer, plots and controls. Test rework. Reviewing and merging pull requests.                                                                                                                                      |
| JlaFelica (Xinyu Jia) | Deterministic random numbers: `rng.py` and `rng_numba.py`; removal of all global `np.random` calls from `agent.py`, `simulation.py` and `movement.py`; the seed carried from the command line through the settings into agent construction and movement; rewrite of `movement.py` around the hash; reproducibility tests and the compiled-versus-serial hash test; design notes in `docs/notes.md`; the parallel decision step (`decideEvents`, `pickSourceU64`, `stepEvents`) and its equivalence test. |
| Dyueran (Yueran Ding) | Benchmarks: `benchmark.py`, serial baseline and thread scaling results with charts in `results/`. Parallel neighbour count with Numba `prange` (`countNearby` in `simulation_parallel.py`) and its test against the serial count. Parallel switch in `runSimulation`, whole-run serial-vs-parallel equivalence test and whole-run benchmark. Fixes: correction duration default, deprecated `distance_matrix` replaced with `cdist`. |

## Run

```powershell
python main.py "A rumour about the subject"
python main.py "A rumour about the subject" --n=500 --steps=400 --seed=42
python main.py "A rumour about the subject" --seed=7
python main.py "A rumour about the subject" --parallel
python main.py "A rumour about the subject" --headless
python main.py "A rumour about the subject" --headless --parallel
python -m unittest discover -s tests -v
```

Omit the rumour argument for an input prompt. Defaults: 500 agents, 400 steps,
seed 42. R replays the same seed. The same code, settings and numerical
environment give the same run: the random numbers are hashed from
(seed, step, agent, stream), so nothing depends on the order in which agents are
updated. Add `--parallel` to use the parallel simulation in the live viewer or
headless mode. The first parallel run may pause briefly while Numba compiles its
functions. See [notes.md](docs/notes.md).

Runs save plots in `results/` and open an album of every PNG in that folder
when they finish. Click a thumbnail to see the full-sized graph; use the
left/right buttons or keyboard arrows to browse. Live runs save the state-count
graph when the viewer closes. The printed elapsed time includes plotting; it
is not a model-only benchmark.

## Controls

| Key         | Action                              |
| ----------- | ----------------------------------- |
| Space       | Pause/resume                        |
| Up / Down   | Speed                               |
| Enter       | Skip intro                          |
| R           | Replay                              |
| S           | Size by direct rumour transmissions |
| G           | Hop colours                         |
| H           | Group outlines                      |
| Click agent | Inspect its traits                  |
| Esc / Q     | Quit                                |

## Display

- Pale: unaware. Red: active rumour spreader. Green: active corrector.
- Grey: inactive. Orange: inactive agent credited with previous transmissions.
- Pink centre: subject/current friend. Violet centre: ex-friend.
- Red outer ring: avoiding the subject. Friendship nodes retain active-state outlines.
- White marker: patient zero. Pink marker/radius: subject/avoidance boundary.
- Size and leaderboard use direct attributed recipients, not downstream reach.
  Counts can tie. No transmission-count cap or guaranteed leading spreader.
- The state-count graph is saved to `results/curve.png` after a live run.
- Plots open in a local thumbnail album at `results/index.html`.

## Code

| File                    | Responsibility                                                         |
| ----------------------- | ---------------------------------------------------------------------- |
| `agent.py`              | States, timers, belief and friendship transitions                      |
| `movement.py`           | Random walk, group visits, avoidance routing                           |
| `simulation.py`         | Population setup, snapshot transmission, statistics                    |
| `rng.py`                | Deterministic random numbers, one hash per (seed, step, agent, stream) |
| `rng_numba.py`          | The same hash as compiled functions, for the parallel run              |
| `simulation_parallel.py` | Parallel movement, timers, neighbour count and decision step with Numba `prange` |
| `benchmark.py`          | Serial and parallel timings, CSV results and charts                    |
| `main.py`               | CLI, defaults, live/headless entry points                              |
| `viewer/window.py`      | Base viewer, panels and controls                                       |
| `viewer/friendships.py` | Friendship and avoidance overlays                                      |
| `plots.py`              | Headless plots                                                         |
| `tests/`                | Regression tests                                                       |

Model rules, equations, methods, defaults and implementation record:
[notes.md](docs/notes.md). Attribution and source links:
[references.md](docs/references.md). Parallel version and benchmarks:
[parallel.md](docs/parallel.md).

## Benchmarks

```powershell
python benchmark.py          # whole serial model, about 10 minutes
python benchmark.py count    # neighbour count: serial vs parallel, 1 to 16 threads
python benchmark.py run      # whole run: serial vs parallel, 1 to 16 threads
```

Timings leave out setup and plotting, use seed 42 and keep the fastest of 3
repeats. Results are saved in `results/` as CSV files and charts. The numbers
below come from one Windows machine with 16 logical threads, so they will
differ on other machines.

### Serial model, 100 steps

| Agents | Seconds | Seconds per step |
| ------ | ------- | ---------------- |
| 500    | 0.58    | 0.0058           |
| 1000   | 1.38    | 0.0138           |
| 2500   | 5.02    | 0.0502           |
| 5000   | 14.87   | 0.1487           |
| 10000  | 50.10   | 0.5010           |

The run time roughly triples each time the population doubles, because every
agent's distance to every other agent is calculated, which grows as N².

![Serial run time](results/benchmark.png)

### Parallel neighbour count

`countNearby` counts the nearby spreaders and correctors for every agent with
Numba `prange`, one agent per loop iteration. It does not build the N×N distance
matrix, and each iteration only writes its own agent's counts, so there are no
race conditions. `tests/test_parallel.py` checks the counts are identical to the
serial ones.

| Agents | 1 thread (s) | 16 threads (s) | Absolute speed-up | Relative speed-up | Efficiency |
| ------ | ------------ | -------------- | ----------------- | ----------------- | ---------- |
| 2500   | 0.0084       | 0.0031         | 6.3×              | 2.7×              | 17%        |
| 5000   | 0.0337       | 0.0072         | 9.4×              | 4.7×              | 29%        |
| 10000  | 0.1357       | 0.0307         | 10.6×             | 4.4×              | 28%        |

Absolute speed-up compares with the serial NumPy count; relative speed-up
compares with the same parallel function on 1 thread; efficiency is relative
speed-up divided by threads. Full results: `results/count_benchmark.csv`.

Findings:

- On 1 thread the compiled count is already 2 to 3 times faster than the serial
  one, because it does not build and scan the N×N matrix.
- Parallelism pays off only with enough work per thread. Below about 1000
  agents the count takes under a millisecond, thread overhead dominates, and the
  timings are noisy.
- Efficiency falls as threads increase (10,000 agents: 100% on 2 threads, 44% on
  8, 28% on 16). Splitting and joining the work costs time, and threads beyond
  the physical cores share a core.
- This is the neighbour count only. Whole-run timings also include movement,
  timers, decisions, and the work needed to copy data between agents and arrays.

![Parallel neighbour count speed-up](results/count_speedup.png)

### Whole run, serial vs parallel

`parallel=True` runs movement, timers, contact counts and event decisions
through Numba array loops. Large batches of event-state updates also use a
Numba loop; small batches stay serial to avoid thread overhead. Copying state to
and from Python `Agent` objects and collecting run statistics still happen
serially.
`tests/test_parallel_run.py` checks that a whole run has the same counts and
changing agent fields as the serial run, including a run with correctors.

| Agents | Serial (s) | Parallel, 1 thread (s) | Parallel, fastest (s) | Absolute speed-up | Relative speed-up |
| ------ | ---------- | ---------------------- | --------------------- | ----------------- | ----------------- |
| 500    | 0.58       | 0.14                   | 0.12 (4 threads)      | 5.0×              | 1.2×              |
| 1000   | 1.38       | 0.38                   | 0.26 (4 threads)      | 5.4×              | 1.5×              |
| 2500   | 5.02       | 1.77                   | 0.93 (4 threads)      | 5.4×              | 1.9×              |
| 5000   | 14.87      | 6.21                   | 2.60 (16 threads)     | 5.7×              | 2.4×              |
| 10000  | 50.10      | 22.23                  | 7.12 (16 threads)     | 7.0×              | 3.1×              |

100 steps, seed 42, fastest of 3 repeats. Full results:
`results/run_benchmark.csv`.

Findings:

- At 10,000 agents, the whole parallel run is 7 times faster than the serial
  run at 16 threads, and 3.1 times faster than the same parallel code on one
  thread.
- The best thread count depends on population size. Two or four threads were
  fastest for the smaller runs; 16 was fastest at 5,000 and 10,000 agents on
  this machine.
- Applying decisions and copying data between Python agents and NumPy arrays
  still take serial time. Keeping the population in arrays between steps could
  reduce that work further.

![Whole run times](results/run_times.png)

![Whole run speed-up](results/run_speedup.png)

## License

Released under the GNU General Public License v3.0. See [LICENSE.md](LICENSE.md).
