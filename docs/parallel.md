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

Stage 4 is where the $O(N^2)$ work is: every agent is compared with every other
agent. Profiling the serial version at 2,500 agents put about 85% of the run
time in the distance calculation inside `rollSpread`, so that is the stage that
was made parallel.

`runSimulation(agents, steps, settings, parallel=True)` replaces `rollSpread`
with `simulation_parallel.stepEvents`. Everything else in the step is the same
code, so the serial and parallel runs cannot drift apart in movement, timers or
avoidance. The parallel module is only imported when `parallel=True`, so the
serial model still runs without Numba installed.

## How the parallel step works

`simulation_parallel.py` uses Numba (`@njit(parallel=True, cache=True)`) and
`prange`:

| Function | Work | Parallel over |
|---|---|---|
| `countNearby` | for each agent, count nearby spreaders and correctors | agents (`prange`) |
| `decideEvents` | for each agent, decide hear / share / correct and pick the source | agents (`prange`) |
| `pickSourceU64` | choose which nearby agent passed the message on | runs inside one agent's iteration |
| `applyDecisions` | apply the state changes | serial, in index order |
| `stepEvents` | turn the agents into arrays, call `decideEvents`, apply | serial wrapper |

Numba compiles only numbers and NumPy arrays, not `Agent` objects, so each step
copies the needed fields (positions, states, traits, generations) into arrays
first.

`countNearby` does not build the $N \times N$ distance matrix. Each iteration
computes one distance at a time, compares it with the radius and discards it.
Time is still $O(N^2)$, but memory falls from $O(N^2)$ (about 800 MB of
distances at 10,000 agents) to $O(N)$.

## Why the result is identical to the serial version

Three things make the parallel step give exactly the same answer as the serial
one, for any number of threads:

1. **Snapshot, then apply.** Every agent reads the states from the start of the
   step. No state changes until every decision has been made, and then the
   changes are applied in index order, as in `rollSpread`.
2. **Each iteration writes only its own slot.** Iteration `i` writes
   `nearbySpreaders[i]`, `nearbyCorrectors[i]`, `decisions[i]`, `sources[i]` and
   `generations[i]`, and nothing else. No two threads write the same memory, so
   there are no race conditions and no locks are needed.
3. **Order-free random numbers.** Each random number is a hash of
   (seed, step, agent, stream) (see [notes.md](notes.md#random-numbers)). Agent
   57 at step 12 gets the same number whichever thread handles it and in
   whatever order. `rng_numba.py` returns bit-identical values to `rng.py`.

The distance is compared as $\sqrt{dx^2 + dy^2} < r$, as in the serial code,
rather than $dx^2 + dy^2 < r^2$, so that rounding at the boundary cannot differ.

## Tests

| Test file | What it checks |
|---|---|
| `tests/test_parallel.py` | a hand-worked 3-agent example, and that `countNearby` matches the serial count for every agent during a 300-agent run |
| `tests/test_parallel_events.py` | one decision step matches `rollSpread` on the first step and mid-run, and two calls give the same answer |
| `tests/test_rng_numba.py` | the compiled hash returns the same values as the Python hash |
| `tests/test_parallel_run.py` | a whole parallel run gives the same counts at every step and the same final agents as the serial run, for a 300-agent run and a 200-agent run with correctors |

All 34 tests pass:

```powershell
python -m unittest discover -s tests -v
```

## Benchmarks

```powershell
python benchmark.py          # whole serial model
python benchmark.py count    # neighbour count, serial vs parallel, 1 to 16 threads
python benchmark.py run      # whole run, serial vs parallel, 1 to 16 threads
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
| 500 | 0.68 |
| 1,000 | 1.77 |
| 2,500 | 6.14 |
| 5,000 | 18.98 |
| 10,000 | 63.85 |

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
| 1,000 | 1.32 | 0.66 | 0.58 (2 threads) | 2.3× | 1.1× |
| 2,500 | 4.69 | 2.16 | 1.71 (2 threads) | 2.7× | 1.3× |
| 5,000 | 14.99 | 6.29 | 4.42 (2 threads) | 3.4× | 1.4× |
| 10,000 | 50.13 | 20.96 | 11.72 (4 threads) | 4.3× | 1.8× |

## Findings

1. **The parallel version is faster even on one thread.** Compiled code and no
   $N \times N$ matrix make the whole run 2 to 2.4 times faster than serial
   before any extra threads are used.

2. **Parallelism needs enough work per thread.** Below about 1,000 agents the
   neighbour count takes under a millisecond; starting and joining threads costs
   as much as the work, and timings are noisy. Speed-up grows with population.

3. **Efficiency falls as threads increase.** For the neighbour count at 10,000
   agents: 100% on 2 threads, 73% on 4, 44% on 8, 28% on 16. Splitting and
   joining work has a cost, and threads beyond the physical cores share a core.

4. **The whole run is limited by Amdahl's law.** Only the decision stage is
   parallel. With parallel fraction $f$, the time on $p$ threads is
   $T_p = T_1\left((1-f) + f/p\right)$. At 10,000 agents, $T_1 = 20.96$ s and
   $T_4 = 11.72$ s give $f \approx 0.59$, so about 41% of the parallel run is
   still serial (movement, timers, copying agents into arrays and back,
   counting). The relative speed-up can therefore never pass about
   $1/(1-f) \approx 2.4\times$, which matches the measured 1.8×.

5. **More threads can be slower.** For the whole run, 8 and 16 threads are slower
   than 4: each step has only a fraction of a second of parallel work, and the
   thread start-up and joining done every step outweighs the saving.

6. **The serial baseline depends on the run state.** The serial NumPy count gets
   cheaper with fewer spreaders, while the parallel count always visits every
   pair, so the neighbour-count speed-up measured at step 0 (one spreader) is a
   conservative figure.

## Limitations and next steps

- Movement, timers and avoidance are still serial. Parallelising movement is the
  biggest remaining gain for the whole run.
- Agents are copied between objects and arrays every step. Keeping the whole
  population in NumPy arrays would remove that cost.
- The contact check is still $O(N^2)$. A grid of cells (only checking agents in
  neighbouring cells) would make it close to $O(N)$.
- Benchmarks are from one machine; numbers will differ elsewhere, but the
  trends should hold.