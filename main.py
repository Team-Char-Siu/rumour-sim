"""Command line entry point"""
import argparse
import json
import math
import os
import time
import webbrowser
from pathlib import Path


def positiveInt(value):
    """Turn command line value into positive whole number"""
    number = int(value)

    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")

    return number


def makeSettings(
    n,
    correctionStrength=0.03,
    groupSpread=33,
    leash=15,
    avoidVisualBuffer=1.15,
    correctionDuration=50,
    correctionRadius=None,
    seed=42,
):
    """Make settings used by simulation"""
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError("population must be a positive integer")

    # keep contact radius similar as population changes
    contactRadius = 4 * math.sqrt(500 / n)

    if correctionRadius is None:
        correctionRadius = contactRadius

    values = [
        correctionStrength,
        groupSpread,
        leash,
        avoidVisualBuffer,
        correctionDuration,
        correctionRadius,
    ]

    if not all(math.isfinite(value) for value in values):
        raise ValueError("settings must be finite")

    if not 0 <= correctionStrength <= 1:
        raise ValueError("invalid correction strength")

    if correctionDuration <= 0 or correctionRadius <= 0:
        raise ValueError("invalid correction duration or radius")

    if not 0 < groupSpread < 50:
        raise ValueError("invalid group spread")

    if not 0 < leash <= min(groupSpread, 50 - groupSpread):
        raise ValueError("invalid leash")

    if avoidVisualBuffer < 1:
        raise ValueError("invalid avoidance buffer")

    return {
        "stepSize": 1.5,
        "contactRadius": contactRadius,
        "rumourStrength": 0.06,
        "correctionStrength": correctionStrength,
        "correctionStart": 60,
        "correctionSeeds": 0,
        "correctionDuration": correctionDuration,
        "correctionRadius": correctionRadius,
        "minInterest": 0.5,
        "subjectDenies": 1.0,
        "avoidRadius": 7,
        "avoidChance": 0.75,
        "noticeAfter": 20,
        "nearRadius": 10,
        "leash": leash,
        "travelChance": 0.003,
        "travelSpeed": 2.0,
        "stayLength": 40,
        "groupSpread": groupSpread,
        "avoidVisualBuffer": avoidVisualBuffer,
        "seed": seed,
    }


def parseArgs(argv=None):
    """Read command line options"""
    parser = argparse.ArgumentParser(
        description="Team Char Siu rumour simulation"
    )

    parser.add_argument("rumour", nargs="?")
    parser.add_argument("--n", type=positiveInt, default=500)
    parser.add_argument("--steps", type=positiveInt, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="run the parallel simulation in the viewer or headless mode",
    )

    parser.add_argument("--correction-strength", type=float, default=0.03)
    parser.add_argument("--group-spread", type=float, default=33)
    parser.add_argument("--leash", type=float, default=15)
    parser.add_argument("--avoid-visual-buffer", type=float, default=1.15)
    parser.add_argument("--correction-radius", type=float, default=None)
    parser.add_argument("--correction-duration", type=positiveInt, default=50)

    args = parser.parse_args(argv)

    if not 0 <= args.seed < 2 ** 32:
        parser.error("seed must be between 0 and 4294967295")

    try:
        settingsFromArgs(args)
    except ValueError as error:
        parser.error(str(error))

    return args


def settingsFromArgs(args):
    """Turn command line arguments into simulation settings"""
    return makeSettings(
        args.n,
        args.correction_strength,
        args.group_spread,
        args.leash,
        args.avoid_visual_buffer,
        args.correction_duration,
        args.correction_radius,
        args.seed,
    )


def buildAgents(n, seed, settings):
    """Make agents patient zero and subject"""
    from movement import configureGroups
    from simulation import makeAgents, seedSpreaders, pickSubject

    configureGroups(settings["groupSpread"])

    agents = makeAgents(n, seed, 0.2, settings["leash"])

    for agent in agents:
        agent.correctionDuration = settings["correctionDuration"]

    seedSpreaders(agents, 1, 0, seed, 0)

    friendRadius = min(4, settings["avoidRadius"] * 0.7)

    return pickSubject(
        agents,
        3,
        friendCount=12,
        lingerCount=4,
        friendRadius=friendRadius,
        seed=seed,
        step=0,
    )


def showResults():
    """Open a slideshow of the saved plots"""
    results = Path("results")
    results.mkdir(parents=True, exist_ok=True)
    images = sorted(results.glob("*.png"))

    if not images:
        print("No result images to show.")
        return

    imageNames = json.dumps([image.name for image in images])

    page = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Simulation results</title>
<style>
* { box-sizing: border-box; }
body { margin: 0; background: #f4f4f4; color: #222;
       font: 16px Arial, sans-serif; }
header { max-width: 1100px; margin: auto; padding: 1rem; }
header h1 { margin: 0 0 .3rem; font-size: 1.4rem; }
header p { margin: 0; color: #666; }
.gallery { max-width: 1100px; margin: auto; padding: 0 1rem 2rem;
           display: grid; grid-template-columns: repeat(auto-fill,
           minmax(min(100%, 260px), 1fr)); gap: 1rem; }
.thumbnail { min-width: 0; padding: 0; border: 1px solid #ddd;
             background: white; color: inherit; text-align: left;
             cursor: pointer; }
.frame { display: grid; place-items: center; width: 100%;
         aspect-ratio: 4 / 3; background: white; overflow: hidden; }
.frame img { display: block; width: 100%; height: 100%;
             object-fit: contain; }
.caption { display: block; padding: .65rem .75rem; }
.viewer { position: fixed; inset: 0; z-index: 2; padding: .75rem;
          display: grid; grid-template-columns: 3.5rem minmax(0, 1fr) 3.5rem;
          grid-template-rows: 2.75rem minmax(0, 1fr) 2.5rem;
          gap: .4rem; background: rgba(15, 15, 15, .97); color: white; }
.viewer[hidden] { display: none; }
.viewer button { border: 0; background: none; color: inherit;
                 font-size: 2rem; cursor: pointer; }
.close { grid-column: 3; grid-row: 1; justify-self: end; }
.previous { grid-column: 1; grid-row: 2; }
.next { grid-column: 3; grid-row: 2; }
.large-image { grid-column: 2; grid-row: 2; width: 100%; height: 100%;
               min-width: 0; min-height: 0; object-fit: contain;
               background: white; }
.viewer-caption { grid-column: 1 / 4; grid-row: 3; align-self: center;
                  text-align: center; color: #ddd; }
@media (max-width: 520px) {
    .viewer { padding: .4rem; grid-template-columns: 2.5rem minmax(0, 1fr) 2.5rem; }
    .viewer button { font-size: 1.5rem; }
}
</style>
<header><h1>Results</h1><p id="count"></p></header>
<main id="gallery" class="gallery"></main>
<div id="viewer" class="viewer" role="dialog" aria-modal="true"
     aria-label="Image preview" hidden>
    <button id="close" class="close" aria-label="Close">&#215;</button>
    <button id="previous" class="previous" aria-label="Previous image">&#8592;</button>
    <img id="large-image" class="large-image" alt="">
    <button id="next" class="next" aria-label="Next image">&#8594;</button>
    <div id="viewer-caption" class="viewer-caption"></div>
</div>
<script>
const images = {{images}};
const gallery = document.getElementById("gallery");
const viewer = document.getElementById("viewer");
let selected = 0;
let lastThumbnail;

function imageTitle(name) {
    return name.replace(/_/g, " ").replace(/\\.png$/i, "");
}

function showImage() {
    const name = images[selected];
    const image = document.getElementById("large-image");
    image.src = encodeURI(name);
    image.alt = imageTitle(name);
    document.getElementById("viewer-caption").textContent =
        imageTitle(name) + " · " + (selected + 1) + " / " + images.length;
}

function openImage(index, thumbnail) {
    selected = index;
    lastThumbnail = thumbnail;
    showImage();
    viewer.hidden = false;
    document.getElementById("close").focus();
}

function moveImage(step) {
    selected = (selected + step + images.length) % images.length;
    showImage();
}

images.forEach((name, index) => {
    const thumbnail = document.createElement("button");
    thumbnail.className = "thumbnail";
    thumbnail.setAttribute("aria-label", "Open " + imageTitle(name));

    const frame = document.createElement("span");
    frame.className = "frame";
    const image = document.createElement("img");
    image.src = encodeURI(name);
    image.alt = imageTitle(name);
    frame.appendChild(image);

    const caption = document.createElement("span");
    caption.className = "caption";
    caption.textContent = imageTitle(name);

    thumbnail.append(frame, caption);
    thumbnail.onclick = () => openImage(index, thumbnail);
    gallery.appendChild(thumbnail);
});

document.getElementById("count").textContent = images.length + " graphs";
document.getElementById("previous").onclick = () => moveImage(-1);
document.getElementById("next").onclick = () => moveImage(1);
document.getElementById("close").onclick = () => {
    viewer.hidden = true;
    lastThumbnail.focus();
};
viewer.onclick = event => {
    if (event.target === viewer) document.getElementById("close").click();
};
document.onkeydown = event => {
    if (viewer.hidden) return;
    if (event.key === "Escape") document.getElementById("close").click();
    if (event.key === "ArrowLeft") moveImage(-1);
    if (event.key === "ArrowRight") moveImage(1);
};
</script>
</html>
""".replace("{{images}}", imageNames.replace("<", "\\u003c"))

    album = (results / "index.html").resolve()
    album.write_text(page, encoding="utf-8")
    print("Results album:", album)

    try:
        if os.name == "nt":
            os.startfile(str(album))
        else:
            webbrowser.open(album.as_uri())
    except OSError:
        print("Open the results album from the path above.")


def main(argv=None):
    args = parseArgs(argv)

    if args.rumour is None:
        rumour = input("Type the rumour: ").strip()
    else:
        rumour = args.rumour

    if rumour == "":
        rumour = "The canteen is closing next week"

    settings = settingsFromArgs(args)

    def build():
        try:
            return buildAgents(args.n, args.seed, settings)
        except ValueError as error:
            raise SystemExit(str(error)) from error

    from simulation import runSimulation, transmissionStats

    if args.headless:
        from plots import (
            plotCurve,
            plotGroupSpreaders,
            plotNearSubject,
            plotTree,
        )

        agents = build()
        Path("results").mkdir(exist_ok=True)

        startTime = time.perf_counter()
        counts, groups, near = runSimulation(
            agents, args.steps, settings, parallel=args.parallel
        )
        stats = transmissionStats(agents)

        curve = Path("results/curve.png")
        groupPlot = Path("results/group_spreaders.png")
        nearPlot = Path("results/near_subject.png")
        treePlot = Path("results/tree.png")

        plotCurve(counts, curve, rumour)
        plotGroupSpreaders(groups, groupPlot)
        plotNearSubject(
            near,
            nearPlot,
            stats["subjectHeardAtStep"],
            settings["nearRadius"],
        )
        plotTree(agents, treePlot)
        print("final counts:", counts[-1])
        print("transmission:", stats)
        print("seconds:", time.perf_counter() - startTime)
    else:
        from viewer import runViewer
        from plots import plotCurve

        agents, history = runViewer(
            build, args.steps, settings, rumour, parallel=args.parallel
        )

        if history:
            results = Path("results")
            results.mkdir(exist_ok=True)
            curve = results / "curve.png"
            plotCurve(history, curve, rumour)
            print("saved results/curve.png")

        print("stopped at step", len(history))
        print("transmission:", transmissionStats(agents))

    showResults()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
