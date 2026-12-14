"""Watch a run in 3D with the model's top-3 forecasts updating live.

Run it with no arguments to pick a run interactively, or use --run. Only the part where the pursuer
and evader actually interact is played unless you pass --full.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import yaml

from forecasting.config import load_config
from forecasting.data import list_run_ids, run_path
from forecasting.inference import Predictor
from forecasting.pipeline import CHECKPOINT
from forecasting.visualizer import interaction_window, load_run, replay


def ask(question: str) -> bool:
    while True:
        answer: str = input(question).strip().lower()

        if answer in ("y", "yes"):
            return True

        if answer in ("n", "no"):
            return False

        print("Please answer y or n.")


def resolve(name: str, runs_dir: Path) -> Path | None:
    """Accepts '188', 'run_188' or 'run_188.csv'."""
    name = name.strip().removesuffix(".csv").removeprefix("run_")
    return run_path(runs_dir, int(name)) if name.isdigit() and run_path(runs_dir, int(name)).is_file() else None


def choose_run(config: dict) -> Path:
    """Ask for a run the model never trained on (a test run, or one not in the split at all)."""
    splits = pd.read_csv(config["paths"]["splits"])
    seen: set[int] = set(splits.loc[splits["split"] != "test", "run_id"].astype(int))
    on_disk: list[int] = list_run_ids(config["paths"]["runs_dir"])
    unseen: list[int] = [run_id for run_id in on_disk if run_id not in seen]
    print(f"Runs the model never saw ({len(unseen)}): " + ", ".join(f"run_{run_id}.csv" for run_id in unseen))

    while True:
        name: str = input("Enter the csv file name (e.g. run_1.csv): ")
        path: Path | None = resolve(name, config["paths"]["runs_dir"])

        if path is not None and int(path.stem.removeprefix("run_")) in unseen:
            return path

        reason = "was used in training or validation" if path is not None else f"was not found in {config['paths']['runs_dir']}"
        print(f"'{name.strip()}' {reason}, choose one of the runs listed above.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run", type=int, default=None, help="open this run directly instead of asking")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed, 1 = real time")
    parser.add_argument("--start", type=float, default=None, help="start time in s (overrides the interaction start)")
    parser.add_argument("--end", type=float, default=None, help="end time in s (overrides the interaction end)")
    parser.add_argument("--full", action="store_true", help="play the whole run, not just the interaction")
    parser.add_argument("--no-truth", action="store_true", help="hide the recorded future")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    predictor = Predictor.load(config["paths"]["output_dir"] / CHECKPOINT)
    with open(config["paths"]["simulator_config"]) as file:
        simulation = yaml.safe_load(file)["simulation"]

    evasion_range, arrival_radius = float(simulation["evasion_range"]), float(simulation["arrival_radius"])

    def play(path: Path) -> None:
        start, end = args.start, args.end

        if not args.full:
            time, states, _, _ = load_run(path)
            window = interaction_window(time, states, evasion_range)

            if window is None:
                print(f"{path.stem}: the pursuer never came within {evasion_range:.0f} m, playing the whole run")
            else:
                start = window[0] if start is None else start
                end = window[1] if end is None else end
                print(f"{path.stem}: playing the interaction, {start:.1f} s to {end:.1f} s "
                      f"(of {time[-1]:.1f} s; --full plays the whole run)")

        replay(predictor, path, speed=args.speed, show_truth=not args.no_truth, start=start, end=end,
               arrival_radius=arrival_radius)

    if args.run is not None:
        play(run_path(config["paths"]["runs_dir"], args.run))
        return

    import matplotlib.pyplot as plt

    question: str = "Do you want a visualization of a particular run? (y/n): "

    while ask(question):
        play(choose_run(config))
        plt.close("all")
        question = "Do you want to visualize another run? (y/n): "


if __name__ == "__main__":
    main()
