# Parallel version and benchmarks

This document covers the parallel version of the rumour simulation: what is
parallel, why the results stay identical to the serial version, how it was
tested, and what the benchmarks show. The model itself is described in
[notes.md](notes.md).

## What is parallel

One step of the serial model (`simulation.stepSimulation`) is:

1. the subject notices avoiders,
2. agents move,
3. timers tick,
4. rumour and correction are decided for every agent (`rollSpread`),
5. the new states are applied, and correctors are seeded on the scheduled step.

Stage 4 has the $O(N^2)$ contact check. With `parallel=True`, movement and timer
updates also run in Numba array loops. The subject moves first because the
other agents use its new position when avoiding it; after that, each agent can
move independently. The serial movement code remains available as a reference.
The parallel module is only imported when `parallel=True`, so serial runs do
not need Numba.

## How the parallel step works

`simulation_parallel.py` uses Numba (`@njit(parallel=True, cache=True)`) and
`prange`:

| Function | Work | Parallel over |
|---|---|---|
| `moveAndTickArrays` | move the subject, then move other agents and tick timers | agents (`prange`) |
| `countNearbyAvoiders` | count avoiders within the subject's notice radius | agents (`prange` reduction) |
| `countNearby` | for each agent, count nearby spreaders and correctors | agents (`prange`) |
| `decideEvents` | for each agent, decide hear / share / correct and pick the source | agents (`prange`) |
| `pickSourceU64` | choose which nearby agent passed the message on | runs inside one agent's iteration |
| `applyDecisionArrays` | update each agent's state after its event | agents (`prange`) |
| `applyDecisions` | use the kernel for 128 or more events; handle smaller batches directly | serial wrapper |
| `stepEvents` | turn the agents into arrays, decide and apply events | serial array wrapper |

Numba compiles numbers and NumPy arrays, not `Agent` objects. Each step copies
the fields needed by its kernels into arrays, then copies changed movement,
timer and event fields back to the agents.
Small event batches stay serial because starting parallel work costs more than
updating a few agents.

`countNearby` does not build the $N \times N$ distance matrix. Each iteration
computes one distance at a time, compares it with the radius and discards it.
Time is still $O(N^2)$, but memory falls from $O(N^2)$ (about 800 MB of
distances at 10,000 agents) to $O(N)$.

## Why the result is identical to the serial version

The parallel step is checked against the serial run at one, two and the
configured maximum number of threads:

1. **Snapshot, then apply.** Every agent reads the states from the start of the
   step. No state changes until every decision has been made. Each update then
   changes only the agent that received that event, so the updates can run in
   any order.
2. **Each iteration writes only its own slot.** Iteration `i` writes
   `nearbySpreaders[i]`, `nearbyCorrectors[i]`, `decisions[i]`, `sources[i]` and
   `generations[i]`, and nothing else. No two threads write the same memory, so
   there are no race conditions and no locks are needed.
3. **Order-free random numbers.** Each random number is a hash of
   (seed, step, agent, stream) (see [notes.md](notes.md#random-numbers)). Agent
   57 at step 12 gets the same number whichever thread handles it and in
   whatever order. `rng_numba.py` returns bit-identical values to `rng.py`.

Movement uses the same scaled distance calculation in both paths so minor
floating-point rounding does not change movement or later contact decisions.

## Tests

| Test file | What it checks |
|---|---|
| `tests/test_parallel.py` | a hand-worked 3-agent example, and that `countNearby` matches the serial count for every agent during a 300-agent run |
| `tests/test_parallel_events.py` | decision steps match `rollSpread`; a large batch of event updates matches the serial agent methods, including friendship changes |
| `tests/test_rng_numba.py` | the compiled hash returns the same values as the Python hash |
| `tests/test_parallel_run.py` | a whole parallel run gives the same counts at every step and the same changing agent fields as the serial run, including a run with correctors; and changing the thread count gives identical results |

All 37 tests pass:

```powershell
python -m unittest discover -s tests -v
```

## Benchmarks

```powershell
python benchmark.py          # whole serial model
python benchmark.py count    # neighbour count, serial vs parallel, 1 to 16 threads
python benchmark.py run      # whole run, serial vs parallel, 1 to 16 threads
python main.py "A rumour about the subject" --parallel  # live parallel viewer
```

Method:

- Only the model is timed; building the agents and plotting are not counted.
- Seed 42, 100 steps, fastest of 3 repeats.
- Population sizes 500, 1,000, 2,500, 5,000 and 10,000.
- The first parallel call is timed separately, because Numba compiles the
  functions (or loads them from its cache) on first use.
- One Windows machine with 16 logical threads; other programs closed. A first
  attempt with a recording program running gave a 5,000-agent serial time more
  than twice too slow, so background load matters.

Definitions:

- **Absolute speed-up** = serial time ÷ parallel time.
- **Relative speed-up** = parallel time on 1 thread ÷ parallel time on $p$ threads.
- **Efficiency** = relative speed-up ÷ $p$.

Results are saved in `results/` as CSV files and charts.

### Serial model

| Agents | 100 steps (s) |
|---|---|
| 500 | 0.58 |
| 1,000 | 1.38 |
| 2,500 | 5.02 |
| 5,000 | 14.87 |
| 10,000 | 50.10 |

Doubling the population roughly triples the time, because the contact check is
$O(N^2)$ while movement and bookkeeping are $O(N)$.

### Neighbour count only

| Agents | 1 thread (s) | 16 threads (s) | Absolute | Relative | Efficiency |
|---|---|---|---|---|---|
| 2,500 | 0.0084 | 0.0031 | 6.3× | 2.7× | 17% |
| 5,000 | 0.0337 | 0.0072 | 9.4× | 4.7× | 29% |
| 10,000 | 0.1357 | 0.0307 | 10.6× | 4.4× | 28% |

### Whole run

| Agents | Serial (s) | 1 thread (s) | Fastest parallel (s) | Absolute | Relative |
|---|---|---|---|---|---|
| 500 | 0.58 | 0.14 | 0.12 (4 threads) | 5.0× | 1.2× |
| 1,000 | 1.38 | 0.38 | 0.26 (4 threads) | 5.4× | 1.5× |
| 2,500 | 5.02 | 1.77 | 0.93 (4 threads) | 5.4× | 1.9× |
| 5,000 | 14.87 | 6.21 | 2.60 (16 threads) | 5.7× | 2.4× |
| 10,000 | 50.10 | 22.23 | 7.12 (16 threads) | 7.0× | 3.1× |

## Findings

1. **The parallel version is faster even on one thread.** Compiled code and no
   $N \times N$ matrix make the whole run about 2.2 to 4 times faster than
   serial before extra threads are used.

2. **Parallelism needs enough work per thread.** Below about 1,000 agents the
   neighbour count takes under a millisecond; starting and joining threads costs
   as much as the work, and timings are noisy. Speed-up grows with population.

3. **Efficiency falls as threads increase.** For the neighbour count at 10,000
   agents: 100% on 2 threads, 73% on 4, 44% on 8, 28% on 16. Splitting and
   joining work has a cost, and threads beyond the physical cores share a core.

4. **The whole run benefits from more parallel work.** At 10,000 agents, 16
   threads made the run 3.1 times faster than the same parallel code on one
   thread. Agent-array conversion, applying events and collecting statistics
   still run serially, so further gains will need to reduce that work too.

5. **The best thread count depends on population size.** Two or four threads
   were fastest for smaller runs; 16 threads were fastest for the 5,000- and
   10,000-agent runs on this machine.


## Limitations and next steps

- Applying decisions and collecting statistics still run serially.
- Agents are copied between objects and arrays every step. Keeping the whole
  population in NumPy arrays would remove that cost.
- The contact check is still $O(N^2)$. A grid of cells (only checking agents in
  neighbouring cells) would make it close to $O(N)$.
- Benchmarks are from one machine; numbers will differ elsewhere, but the
  trends should hold.
