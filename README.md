# Rumour simulation - Team Char Siu

<p align="center">
  <a href="https://www.python.org/">
    <img src="https://thumb.wikimedia.org/wikipedia/commons/thumb/0/0a/Python.svg/1280px-Python.svg.png" alt="Python logo" width="160">
  </a>
</p>

Mobile-agent rumour model. Python, NumPy, SciPy, Numba, Arcade.
Serial and parallel versions; the parallel run gives identical results. See [Benchmarks](#benchmarks).

Project repository: [Team Char Siu / rumour-sim](https://github.com/Team-Char-Siu/rumour-sim).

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

## Simulation Code ZIP

Include the project source and tests, `requirements.txt`, `README.md`,
`LICENSE.md`, and the `docs/` folder. The docs include the model notes,
references, and the parallel implementation and benchmark findings.

## Team

| Member                | Contributions                                                                                                                                                                                                                                                                                                                                             |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Linkhoge              | Project setup and repository workflow. Base model: agents, groups, rumour and correction transmission, friendship and avoidance rules. Viewer, plots and controls. Test rework. Reviewing and merging pull requests.                                                                                                                                      |
| JlaFelica (Xinyu Jia) | Deterministic random numbers: `rng.py` and `rng_numba.py`; removal of all global `np.random` calls from `agent.py`, `simulation.py` and `movement.py`; the `--seed` option through the CLI. Rewrite of `movement.py` around the hash. Reproducibility tests and the compiled-versus-serial hash test, 27 tests in total. Design notes in `docs/notes.md`. |
| Dyueran (Yueran Ding) | Benchmarks: `benchmark.py`, serial baseline and thread scaling results with charts in `results/`. Parallel neighbour count with Numba `prange` (`countNearby` in `simulation_parallel.py`) and its test against the serial count. Parallel switch in `runSimulation`, whole-run serial-vs-parallel equivalence test and whole-run benchmark. Fixes: correction duration default, deprecated `distance_matrix` replaced with `cdist`. |

## Run

```powershell
python main.py "A rumour about the subject"
python main.py "A rumour about the subject" --n=500 --steps=400 --seed=42
python main.py "A rumour about the subject" --seed=7
python main.py "A rumour about the subject" --headless
python -m unittest discover -s tests -v
```

Omit the rumour argument for an input prompt. Defaults: 500 agents, 400 steps,
seed 42. R replays the same seed. The same code, settings and numerical
environment give the same run: the random numbers are hashed from
(seed, step, agent, stream), so nothing depends on the order in which agents are
updated. See [notes.md](docs/notes.md).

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
| `simulation_parallel.py` | Parallel neighbour count and decision step with Numba `prange`        |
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
| 500    | 0.68    | 0.0067           |
| 1000   | 1.77    | 0.0177           |
| 2500   | 6.14    | 0.0614           |
| 5000   | 18.98   | 0.1898           |
| 10000  | 63.85   | 0.6385           |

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
- These timings were taken at step 0, with one spreader. The serial NumPy count
  gets faster when there are fewer spreaders, so the speed-up depends on the
  state of the run.
- This is the neighbour count only, not the whole run. The whole-run speed-up
  will be lower until the decision step and movement are parallel too
  (Amdahl's law).

![Parallel neighbour count speed-up](results/count_speedup.png)

### Whole run, serial vs parallel

`runSimulation(agents, steps, settings, parallel=True)` uses the parallel
decision step (`stepEvents`) instead of `rollSpread`; everything else in the
step is unchanged. `tests/test_parallel_run.py` checks that a whole parallel run
gives exactly the same counts and agents as the serial run, including a run with
correctors.

| Agents | Serial (s) | Parallel, 1 thread (s) | Parallel, fastest (s) | Absolute speed-up | Relative speed-up |
| ------ | ---------- | ---------------------- | --------------------- | ----------------- | ----------------- |
| 1000   | 1.32       | 0.66                   | 0.58 (2 threads)      | 2.3×              | 1.1×              |
| 2500   | 4.69       | 2.16                   | 1.71 (2 threads)      | 2.7×              | 1.3×              |
| 5000   | 14.99      | 6.29                   | 4.42 (2 threads)      | 3.4×              | 1.4×              |
| 10000  | 50.13      | 20.96                  | 11.72 (4 threads)     | 4.3×              | 1.8×              |

100 steps, seed 42, fastest of 3 repeats. Full results:
`results/run_benchmark.csv`.

Findings:

- On 1 thread the parallel version is already 2 to 2.4 times faster than the
  serial one, from compiled code and no N×N distance matrix.
- Extra threads help much less than for the neighbour count alone. From the 1-
  and 4-thread times at 10,000 agents, about 41% of the parallel run is still
  serial (movement, timers, converting agents to arrays and back, counting
  states), so by Amdahl's law the relative speed-up cannot pass about 2.4×.
- 8 and 16 threads are slower than 4: each step has only a fraction of a second
  of parallel work, so starting and joining threads costs more than it saves,
  and threads beyond the physical cores share a core.
- Parallelising movement and keeping agents in arrays between steps would be
  the next improvement.

![Whole run times](results/run_times.png)

![Whole run speed-up](results/run_speedup.png)

## License

Released under the GNU General Public License v3.0. See [LICENSE.md](LICENSE.md).
