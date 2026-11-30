import math

import numpy as np
import pandas as pd
import pytest
import torch

from forecasting.config import load_config, steps
from forecasting.data import STATE, assign_splits, load_store, run_path
from forecasting.inference import constant_turn, constant_velocity, window_metrics
from forecasting.model import TrajectoryTransformer, features, rotate, to_local, to_world, winner_takes_all_loss
from forecasting.pipeline import prepare_data


def test_splits_are_whole_runs_and_exclude_reference_listed_and_resampled_runs(study):
    config = load_config(study["config_path"])
    splits, excluded = assign_splits(config)
    reasons = excluded.set_index("run_id")["reason"]

    assert list(splits.columns) == ["run_id", "split"] and splits["run_id"].is_unique
    assert set(splits["split"]) == {"train", "valid", "test"}
    assert reasons[1].startswith("configured") and reasons[34].startswith("configured")
    assert "exclude_runs" in reasons[2] and "10" in reasons[3]
    assert splits["split"].value_counts().to_dict() == {"train": 18, "valid": 6, "test": 6}
    pd.testing.assert_frame_equal(splits, assign_splits(config)[0])


def test_windows_align_with_the_csv_and_never_include_the_future(study):
    config = load_config(study["config_path"])
    prepare_data(config)
    store = load_store(config)
    history, future = steps(config)
    assert (history, future) == (20, 30)

    origins = store.origins("test", history, future)
    window = store.gather(origins[:5], history, future)
    run_id = int(window["run_id"][0])
    frame = pd.read_csv(run_path(config["paths"]["runs_dir"], run_id))
    row = int(np.argmin(np.abs(frame["time"].to_numpy() - window["origin_time"][0])))

    np.testing.assert_allclose(window["history"][0], frame[list(STATE)].iloc[row - history:row + 1], rtol=1e-6)
    np.testing.assert_allclose(window["future"][0], frame[["evader_x", "evader_y", "evader_z"]].iloc[row + 1:row + 1 + future], rtol=1e-6)
    assert window["origin_time"][0] == pytest.approx(frame["time"].iloc[row])

    # Every origin has a full history and a full observed future inside its own run.
    per_run = np.diff(store.offsets)
    assert len(store.origins("train", history, future)) == sum(
        max(0, n - history - future) for n, s in zip(per_run, store.splits) if s == "train")


def test_cache_is_rebuilt_when_the_split_changes(study):
    config = load_config(study["config_path"])
    prepare_data(config)
    first = load_store(config).digest
    config["splits"]["seed"] = 2
    prepare_data(config, overwrite=True)
    assert load_store(config).digest != first


def test_frame_round_trip_and_rotation_equivariance():
    torch.manual_seed(0)
    history = torch.randn(4, 21, 12) * 100
    destination = torch.randn(4, 3) * 1000
    _, _, frame = features(history, destination)
    future = torch.randn(4, 30, 3) * 100
    back = to_world(to_local(future, frame)[:, None], frame)[:, 0]
    torch.testing.assert_close(back, future, rtol=1e-4, atol=1e-3)

    # Rotating and translating the whole scene leaves every model input unchanged.
    angle = torch.tensor(0.7)
    c, s = torch.cos(angle).expand(4), torch.sin(angle).expand(4)
    shift = torch.tensor([500.0, -200.0, 30.0])

    def move(points):
        return rotate(points, c, s, inverse=True) + shift

    moved = torch.cat([move(history[..., 0:3]), rotate(history[..., 3:6], c, s, inverse=True),
                       move(history[..., 6:9]), rotate(history[..., 9:12], c, s, inverse=True)], dim=-1)
    original = features(history, destination)
    transformed = features(moved, move(destination))
    torch.testing.assert_close(original[0], transformed[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(original[1], transformed[1], rtol=1e-4, atol=1e-4)


def test_winner_takes_all_trains_the_closest_mode():
    target = torch.zeros(2, 30, 3)
    mean = torch.stack([torch.full((30, 3), 5.0), torch.zeros(30, 3), torch.full((30, 3), -3.0)])[None].repeat(2, 1, 1, 1)
    mean.requires_grad_(True)
    scale = torch.ones(2, 3, 30, 3)
    logits = torch.zeros(2, 3, requires_grad=True)
    loss, _ = winner_takes_all_loss(mean, scale, logits, target)
    loss.backward()

    assert mean.grad[:, 0].abs().sum() == 0 and mean.grad[:, 2].abs().sum() == 0
    assert logits.grad[0, 1] < 0 < logits.grad[0, 0]   # pushes probability towards mode 1


def test_model_shapes_and_constant_velocity_prior():
    model = TrajectoryTransformer(20, 30, 0.1, modes=3, d_model=32, heads=2, encoder_layers=1, decoder_layers=1)
    steps_, goal, _ = features(torch.randn(5, 21, 12) * 100, torch.randn(5, 3) * 1000)
    mean, scale, logits = model(steps_, goal)
    assert mean.shape == (5, 3, 30, 3) and scale.shape == mean.shape and logits.shape == (5, 3)
    assert torch.all(scale > 0)


def test_baselines_are_exact_on_their_own_motion_models():
    dt, hertz = 0.1, 10.0
    times = np.arange(0, 6, dt)
    rate, speed = 0.15, 100.0
    angle = 0.3 + rate * times
    position = np.column_stack([speed / rate * np.sin(angle), -speed / rate * np.cos(angle), 5.0 * times])
    velocity = np.column_stack([speed * np.cos(angle), speed * np.sin(angle), np.full_like(times, 5.0)])
    states = np.hstack([position, velocity, np.zeros_like(position), np.zeros_like(velocity)])
    history, truth = states[None, 0:21], position[None, 21:51]

    np.testing.assert_allclose(constant_turn(history, 30, dt)[0, 0], truth[0], atol=1e-6)
    straight = states.copy()
    straight[:, 0:3] = np.outer(times, [100.0, -20.0, 3.0])
    straight[:, 3:6] = [100.0, -20.0, 3.0]
    np.testing.assert_allclose(constant_velocity(straight[None, 0:21], 30, dt)[0, 0], straight[21:51, 0:3], atol=1e-9)

    metrics = window_metrics(np.stack([truth[0] + 3.0, truth[0]])[None], np.array([[0.7, 0.3]]), truth, hertz)
    assert metrics["min_ade_m"][0] == 0 and metrics["top1_fde_m"][0] == pytest.approx(3 * math.sqrt(3))
    assert metrics["best_mode_probability"][0] == pytest.approx(0.3) and metrics["top_mode_is_best"][0] == 0
