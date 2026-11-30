"""Forecast the evader's next 3 s from a run CSV, as seen at --time.

Rows after --time are never read. Prints the three trajectories and their probabilities as JSON.
"""
import csv
import json
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np

from forecasting.config import load_config
from forecasting.data import DESTINATION, STATE
from forecasting.inference import Predictor
from forecasting.pipeline import CHECKPOINT


def read_until(path: str, time: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read rows up to and including `time`, then stop, so the future is never even parsed."""
    times, states, destination = [], [], None

    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            current = float(row["time"])

            if time is not None and current > time + 1e-6:
                raise SystemExit(f"--time {time} is not a sample time in {path}")

            times.append(current)
            states.append([float(row[column]) for column in STATE])
            destination = [float(row[column]) for column in DESTINATION]

            if time is not None and abs(current - time) <= 1e-6:
                break
        else:
            if time is not None:
                raise SystemExit(f"--time {time} is after the last row of {path}")

    return np.array(times), np.array(states), np.array(destination)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--time", type=float, default=None, help="forecast origin in seconds (default: last row)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    predictor = Predictor.load(config["paths"]["output_dir"] / CHECKPOINT)
    times, states, destination = read_until(args.csv, args.time)

    if len(times) < predictor.history_steps + 1:
        raise SystemExit(f"need {predictor.history_steps + 1} rows of history before the origin, got {len(times)}")

    forecast = predictor.predict(states[-(predictor.history_steps + 1):], destination)
    result = {
        "origin_time": float(times[-1]),
        "trajectories": [{
            "rank": rank + 1,
            "probability": float(forecast.probabilities[0, rank]),
            "times": (times[-1] + forecast.lead_times).round(6).tolist(),
            "positions_m": forecast.trajectories[0, rank].round(3).tolist(),
        } for rank in range(forecast.probabilities.shape[1])],
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
