"""Time the serial model for different population sizes"""
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


if __name__ == "__main__":
    rows = runBenchmarks()
    saveCsv(rows, Path("results/benchmark.csv"))
    plotTimes(Path("results/benchmark.csv"), Path("results/benchmark.png"))