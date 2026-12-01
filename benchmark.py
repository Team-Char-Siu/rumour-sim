"""Time the serial model for different population sizes"""
import csv
import time
from pathlib import Path

from main import makeSettings, buildAgents
from simulation import runSimulation

SIZES = [500, 1000, 2500, 5000, 10000]
STEPS = 100
REPEATS = 3
SEED = 42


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


if __name__ == "__main__":
    rows = runBenchmarks()
    saveCsv(rows, Path("results/benchmark.csv"))