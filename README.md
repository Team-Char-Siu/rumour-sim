# Rumour simulation - Team Char Siu

<p align="center">
  <a href="https://www.python.org/">
    <img src="https://thumb.wikimedia.org/wikipedia/commons/thumb/0/0a/Python.svg/1280px-Python.svg.png" alt="Python logo" width="160">
  </a>
</p>

Serial mobile-agent rumour model. Python, NumPy, SciPy, Arcade.
Parallel implementation and benchmarks: pending.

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
| JlaFelica (Xinyu Jia) | Deterministic random numbers: `rng.py` and `rng_numba.py`; removal of all global `np.random` calls from `agent.py`, `simulation.py` and `movement.py`; the `--seed` option through the CLI. Rewrite of `movement.py` around the hash. Reproducibility tests and the compiled-versus-serial hash test, 27 tests in total. Design notes in `docs/notes.md`. |
| (third member) | Parallel implementation and benchmarks. |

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
| `main.py`               | CLI, defaults, live/headless entry points                              |
| `viewer/window.py`      | Base viewer, panels and controls                                       |
| `viewer/friendships.py` | Friendship and avoidance overlays                                      |
| `plots.py`              | Headless plots                                                         |
| `tests/`                | Regression tests                                                       |

Model rules, equations, methods, defaults and implementation record:
[notes.md](docs/notes.md). Attribution and source links:
[references.md](docs/references.md).

## License

Released under the GNU General Public License v3.0. See [LICENSE](LICENSE).
