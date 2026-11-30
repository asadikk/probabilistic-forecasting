import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting.config import load_config, steps
from forecasting.data import STATE, load_store, run_path
from forecasting.inference import Predictor
from forecasting.pipeline import CHECKPOINT, evaluate, prepare_data, train
from forecasting.visualizer import load_run, replay


FORECASTER = Path(__file__).resolve().parents[1]


def run_script(name: str, *args: str) -> str:
    result = subprocess.run([sys.executable, str(FORECASTER / name), *args], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.fixture
def trained(study):
    config = load_config(study["config_path"])
    prepare_data(config)
    summary = train(config, log=lambda message: None)
    return study, config, summary


def test_train_evaluate_and_reload(trained):
    study, config, summary = trained
    checkpoint = config["paths"]["output_dir"] / CHECKPOINT
    assert checkpoint.is_file() and 1 <= summary["best_epoch"] <= 2

    store = load_store(config)
    history, future = steps(config)
    window = store.gather(store.origins("test", history, future)[:50], history, future)
    first = Predictor.load(checkpoint).predict(window["history"], window["destination"])
    second = Predictor.load(checkpoint).predict(window["history"], window["destination"])
    np.testing.assert_array_equal(first.trajectories, second.trajectories)

    assert first.trajectories.shape == (50, 3, 30, 3)
    np.testing.assert_allclose(first.probabilities.sum(axis=1), 1.0, rtol=1e-5)
    assert np.all(np.diff(first.probabilities, axis=1) <= 1e-7)            # most likely first
    np.testing.assert_allclose(first.lead_times, np.arange(1, 31) / 10)

    table = evaluate(config, log=lambda message: None)
    assert set(table["model"]) == {"transformer_top3", "constant_velocity", "constant_turn"}
    assert (table["min_fde_m"] <= table["top1_fde_m"] + 1e-9).all()
    evaluation = config["paths"]["output_dir"] / "evaluation"
    assert (evaluation / "error_by_horizon.png").stat().st_size > 0
    assert (evaluation / "probability_calibration.csv").is_file()


def test_predict_cli_reads_only_rows_up_to_the_origin(trained, tmp_path):
    study, config, _ = trained
    source = run_path(config["paths"]["runs_dir"], 5)
    lines = source.read_text().splitlines()
    origin_line = next(i for i, line in enumerate(lines[1:], start=1) if line.split(",")[1] == "3.0")
    poisoned = tmp_path / "poisoned.csv"
    poisoned.write_text("\n".join(lines[:origin_line + 1] + ["5,NOT,A,ROW"] * 20) + "\n")

    arguments = ("--config", str(study["config_path"]), "--time", "3.0")
    full = json.loads(run_script("predict.py", *arguments, "--csv", str(source)))
    cut = json.loads(run_script("predict.py", *arguments, "--csv", str(poisoned)))

    assert full == cut and full["origin_time"] == pytest.approx(3.0)
    assert [t["rank"] for t in full["trajectories"]] == [1, 2, 3]
    assert full["trajectories"][0]["times"][-1] == pytest.approx(6.0)


def test_visualizer_forecasts_each_frame_from_the_past_only(trained):
    _, config, _ = trained
    predictor = Predictor.load(config["paths"]["output_dir"] / CHECKPOINT)
    path = run_path(config["paths"]["runs_dir"], 5)
    times, states, destination, _ = load_run(path)

    figure, update, forecasts = replay(predictor, path, show=False)
    assert min(forecasts) == 20 and max(forecasts) == len(times) - 1     # every frame with 2 s of history

    # Each frame's forecast equals a forecast made from rows up to and including that frame only.
    for index in (20, 33, len(times) - 1):
        alone = Predictor.load(config["paths"]["output_dir"] / CHECKPOINT).predict(states[index - 20:index + 1], destination)
        np.testing.assert_allclose(forecasts[index].trajectories, alone.trajectories, rtol=1e-4, atol=1e-3)
        update(index)

    update(5)                                                             # before 2 s of history: no forecast, no error


def test_interaction_window_covers_only_the_close_encounter():
    from forecasting.visualizer import interaction_window

    time = np.arange(0, 60.05, 0.1)
    states = np.zeros((len(time), 12))
    states[:, 6] = np.abs(time - 30.0) * 100.0                           # pursuer 3 km away, closest at 30 s, then leaves

    start, end = interaction_window(time, states, evasion_range=800.0)
    assert start == pytest.approx(22.1 - 2.0) and end == pytest.approx(37.9 + 1.0)
    assert interaction_window(time, states, evasion_range=15.0) == (pytest.approx(27.9), pytest.approx(31.1))
    states[:, 6] = 5000.0
    assert interaction_window(time, states, evasion_range=800.0) is None
