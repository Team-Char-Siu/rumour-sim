"""Time the serial model and the parallel neighbour count

Run the whole serial model:      py benchmark.py
Run the neighbour count only:    py benchmark.py count
"""
import csv
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

from agent import SPREADER, CORRECTOR
from main import makeSettings, buildAgents
from simulation import runSimulation, getPositions, getStates

SIZES = [500, 1000, 2500, 5000, 10000]
STEPS = 100
REPEATS = 3
SEED = 42
THREADS = [1, 2, 4, 8, 16]


def timeSerial(n, steps, seed):
    """Seconds taken by runSimulation only, setup is not counted"""
    settings = makeSettings(n, seed=seed)
    agents = buildAgents(n, seed, settings)

    start = time.perf_counter()
    runSimulation(agents, steps, settings)
    end = time.perf_counter()

    return end - start


def runBenchmarks():
    """Time every population size and keep the fastest repeat"""
    rows = []

    for n in SIZES:
        times = []

        for repeat in range(REPEATS):
            times.append(timeSerial(n, STEPS, SEED))

        best = min(times)
        perStep = best / STEPS

        print(n, "agents:", round(best, 3), "s in total,", round(perStep, 4), "s per step")
        rows.append([n, STEPS, best, perStep])

    return rows


def saveCsv(rows, path):
    """Save the benchmark table as a CSV file"""
    path.parent.mkdir(exist_ok=True)

    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["agents", "steps", "serial_seconds", "seconds_per_step"])
        writer.writerows(rows)

    print("saved", path)


def plotTimes(csvPath, pngPath):
    """Draw run time against population size from the CSV file"""
    sizes = []
    seconds = []

    with open(csvPath, newline="") as file:
        reader = csv.reader(file)
        next(reader)

        for row in reader:
            sizes.append(int(row[0]))
            seconds.append(float(row[2]))

    plt.figure()
    plt.plot(sizes, seconds, marker="o", label="Serial")
    plt.xlabel("Number of agents")
    plt.ylabel("Time for " + str(STEPS) + " steps (seconds)")
    plt.title("Serial run time by population size")
    plt.grid(True)
    plt.legend()
    plt.savefig(pngPath, bbox_inches="tight")
    plt.close()

    print("saved", pngPath)


def serialCount(positions, states, radius):
    """The neighbour count exactly as rollSpread does it"""
    distances = cdist(positions, positions)
    close = distances < radius
    np.fill_diagonal(close, False)

    spreaders = close[:, states == SPREADER].sum(axis=1)
    correctors = close[:, states == CORRECTOR].sum(axis=1)
    return spreaders, correctors


def fastest(function, *arguments):
    """Run a function REPEATS times and return the fastest time"""
    times = []

    for repeat in range(REPEATS):
        start = time.perf_counter()
        function(*arguments)
        times.append(time.perf_counter() - start)

    return min(times)


def runCountBenchmarks():
    """Time the neighbour count: serial, then parallel with more threads"""
    import numba
    from simulation_parallel import countNearby

    rows = []

    for n in SIZES:
        settings = makeSettings(n, seed=SEED)
        agents = buildAgents(n, SEED, settings)
        positions = getPositions(agents)
        states = np.array(getStates(agents))
        radius = settings["contactRadius"]

        start = time.perf_counter()
        countNearby(positions, states, radius, radius)
        firstCall = time.perf_counter() - start

        serialTime = fastest(serialCount, positions, states, radius)
        oneThreadTime = None

        for threads in THREADS:
            if threads > numba.config.NUMBA_NUM_THREADS:
                break

            numba.set_num_threads(threads)
            parallelTime = fastest(countNearby, positions, states, radius, radius)

            if oneThreadTime is None:
                oneThreadTime = parallelTime

            absolute = serialTime / parallelTime
            relative = oneThreadTime / parallelTime
            efficiency = relative / threads

            print(n, "agents,", threads, "threads:", round(parallelTime, 4), "s,",
                  "absolute", round(absolute, 1), "x, relative", round(relative, 1),
                  "x, efficiency", round(efficiency * 100), "%")
            rows.append([n, threads, firstCall, serialTime, parallelTime,
                         absolute, relative, efficiency])

        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)

    return rows


def saveCountCsv(rows, path):
    """Save the neighbour count benchmark as a CSV file"""
    path.parent.mkdir(exist_ok=True)

    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["agents", "threads", "first_call_seconds", "serial_seconds",
                         "parallel_seconds", "absolute_speedup", "relative_speedup",
                         "efficiency"])
        writer.writerows(rows)

    print("saved", path)


def plotSpeedup(csvPath, pngPath, title="Parallel neighbour count: speed-up by threads"):
    """Draw relative speed-up against threads, one line per population size"""
    lines = {}

    with open(csvPath, newline="") as file:
        reader = csv.reader(file)
        next(reader)

        for row in reader:
            n = int(row[0])

            if n not in lines:
                lines[n] = ([], [])

            lines[n][0].append(int(row[1]))
            lines[n][1].append(float(row[6]))

    plt.figure()

    for n in lines:
        plt.plot(lines[n][0], lines[n][1], marker="o", label=str(n) + " agents")

    allThreads = lines[n][0]
    plt.plot(allThreads, allThreads, linestyle="--", color="grey", label="Ideal")
    plt.xlabel("Threads")
    plt.ylabel("Relative speed-up")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.savefig(pngPath, bbox_inches="tight")
    plt.close()

    print("saved", pngPath)


def timeRun(n, steps, seed, parallel):
    """Seconds taken by a whole run, serial or parallel, setup not counted"""
    settings = makeSettings(n, seed=seed)
    agents = buildAgents(n, seed, settings)

    start = time.perf_counter()
    runSimulation(agents, steps, settings, parallel)
    end = time.perf_counter()

    return end - start


def runWholeRunBenchmarks():
    """Time whole runs: serial, then parallel with more threads"""
    import numba

    rows = []

    start = time.perf_counter()
    timeRun(SIZES[0], 2, SEED, True)
    firstCall = time.perf_counter() - start
    print("first parallel run (compiling or loading the cache):", round(firstCall, 2), "s")

    for n in SIZES:
        serialTime = min(timeRun(n, STEPS, SEED, False) for repeat in range(REPEATS))
        oneThreadTime = None

        for threads in THREADS:
            if threads > numba.config.NUMBA_NUM_THREADS:
                break

            numba.set_num_threads(threads)
            parallelTime = min(
                timeRun(n, STEPS, SEED, True) for repeat in range(REPEATS)
            )

            if oneThreadTime is None:
                oneThreadTime = parallelTime

            absolute = serialTime / parallelTime
            relative = oneThreadTime / parallelTime
            efficiency = relative / threads

            print(n, "agents,", threads, "threads:", round(parallelTime, 2), "s,",
                  "serial", round(serialTime, 2), "s, absolute", round(absolute, 1),
                  "x, relative", round(relative, 1), "x, efficiency",
                  round(efficiency * 100), "%")
            rows.append([n, threads, firstCall, serialTime, parallelTime,
                         absolute, relative, efficiency])

        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)

    return rows


def plotWholeRun(csvPath, pngPath):
    """Draw serial and parallel whole-run times against population size"""
    sizes = []
    serial = []
    best = {}

    with open(csvPath, newline="") as file:
        reader = csv.reader(file)
        next(reader)

        for row in reader:
            n = int(row[0])

            if n not in best:
                sizes.append(n)
                serial.append(float(row[3]))
                best[n] = float(row[4])

            best[n] = min(best[n], float(row[4]))

    plt.figure()
    plt.plot(sizes, serial, marker="o", label="Serial")
    plt.plot(sizes, [best[n] for n in sizes], marker="o", label="Parallel (fastest thread count)")
    plt.xlabel("Number of agents")
    plt.ylabel("Time for " + str(STEPS) + " steps (seconds)")
    plt.title("Whole run: serial vs parallel")
    plt.grid(True)
    plt.legend()
    plt.savefig(pngPath, bbox_inches="tight")
    plt.close()

    print("saved", pngPath)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        rows = runWholeRunBenchmarks()
        saveCountCsv(rows, Path("results/run_benchmark.csv"))
        plotWholeRun(Path("results/run_benchmark.csv"), Path("results/run_times.png"))
        plotSpeedup(Path("results/run_benchmark.csv"), Path("results/run_speedup.png"),
                    "Whole run: speed-up by threads")
    elif len(sys.argv) > 1 and sys.argv[1] == "count":
        rows = runCountBenchmarks()
        saveCountCsv(rows, Path("results/count_benchmark.csv"))
        plotSpeedup(Path("results/count_benchmark.csv"), Path("results/count_speedup.png"))
    else:
        rows = runBenchmarks()
        saveCsv(rows, Path("results/benchmark.csv"))
        plotTimes(Path("results/benchmark.csv"), Path("results/benchmark.png"))