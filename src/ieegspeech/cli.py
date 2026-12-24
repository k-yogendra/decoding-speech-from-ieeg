"""The ieegspeech command."""

from __future__ import annotations

import argparse
import time


def main(argv=None):
    from .experiments import STAGES

    parser = argparse.ArgumentParser(
        prog="ieegspeech",
        description="Decode speech against music from intracranial EEG. Download the recordings, "
        "run the experiments, then redraw figures and tables from the saved results.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    get = sub.add_parser("download", help="fetch the recordings from OpenNeuro")
    get.add_argument("--all", action="store_true", help="all 46 patients (5.7 GB), not only sub-20")
    get.add_argument("--connections", type=int, default=16, help="parallel connections")
    run = sub.add_parser("run", help="run one stage of the study, or all of them")
    run.add_argument("stage", choices=[*STAGES, "all"])
    run.add_argument("--workers", type=int, default=None, help="parallel worker processes")
    fig = sub.add_parser("figures", help="redraw the figures and summary.md from saved results")
    film = sub.add_parser("animate", help="brain activity during the film, as a GIF or a video")
    film.add_argument("--video", action="store_true", help="MP4 of the whole film, not a GIF")
    for p in (get, run, fig, film):
        p.add_argument("--data", default="data", help="folder with the recordings")
    for p in (run, fig, film):
        p.add_argument("--results", default="results", help="folder for tables and figures")
        p.add_argument("--cache", default="cache", help="folder for cached envelopes")
    args = parser.parse_args(argv)

    if args.command == "download":
        from pathlib import Path

        from . import dataset

        patients = dataset.cohort() if args.all else [dataset.CASE]
        dataset.download(patients, Path(args.data) / dataset.DATASET, args.connections)
        return

    from . import plots, summary
    from .study import Study

    study = Study(
        results=args.results,
        cache=args.cache,
        data=args.data,
        workers=getattr(args, "workers", None),
    )
    if args.command == "animate":
        from . import animation

        jobs = [(study, theme, args.video) for theme in animation.THEMES]
        paths = [p for written in study.map(animation.animate, jobs) for p in written]
        paths.append(animation.card(study))
        print("wrote", ", ".join(str(p) for p in paths))
        return

    if args.command == "run":
        for name in STAGES if args.stage == "all" else [args.stage]:
            start = time.time()
            print(name, flush=True)
            STAGES[name](study)
            print(f"{name} finished in {time.time() - start:.0f} s", flush=True)
    drawn = plots.draw_all(study)
    path = summary.write(study)
    print(f"drew {len(drawn)} figures in {study.results / 'figures'} and wrote {path}")


if __name__ == "__main__":
    main()
