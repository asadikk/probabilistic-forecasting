"""Small fake runs in the simulator's CSV format, so the tests don't need real data or the simulator."""


from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml


COLUMNS = [
    "run_id", "time",
    "pursuer_x", "pursuer_y", "pursuer_z", "pursuer_vx", "pursuer_vy", "pursuer_vz",
    "evader_x", "evader_y", "evader_z", "evader_vx", "evader_vy", "evader_vz",
    "outcome", "intercepted", "destination_x", "destination_y", "destination_z",
]


def engagement(rng: np.random.Generator, duration: float, hertz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evader turning at a random constant rate; pursuer flying a straight line towards it."""
    times = np.arange(int(round(duration * hertz)) + 1) / hertz
    speed, rate, heading = rng.uniform(80, 130), rng.uniform(-0.2, 0.2), rng.uniform(0, 2 * np.pi)
    start = np.array([*rng.uniform(-3000, 3000, 2), rng.uniform(800, 2500)])
    angle = heading + rate * times
    climb = rng.uniform(-5, 5)
    velocity = np.column_stack([speed * np.cos(angle), speed * np.sin(angle), np.full_like(times, climb)])
    evader = start + np.cumsum(velocity, axis=0) / hertz - velocity[0] / hertz
    pursuer_start = evader[0] + rng.uniform(-3000, 3000, 3) * np.array([1, 1, 0.1])
    pursuer_velocity = (evader[-1] - pursuer_start) / max(times[-1], 1e-6)
    pursuer = pursuer_start + times[:, None] * pursuer_velocity
    states = np.hstack([pursuer, np.tile(pursuer_velocity, (len(times), 1)), evader, velocity])
    return times, states, start + np.array([4000.0, 0.0, -500.0])


def write_run(path: Path, run_id: int, times: np.ndarray, states: np.ndarray, destination: np.ndarray) -> Path:
    data = pd.DataFrame(states, columns=COLUMNS[2:14])
    data.insert(0, "time", times)
    data.insert(0, "run_id", run_id)
    data["outcome"], data["intercepted"] = "miss", 0
    data["destination_x"], data["destination_y"], data["destination_z"] = destination
    path.parent.mkdir(parents=True, exist_ok=True)
    data[COLUMNS].to_csv(path, index=False)
    return path


def make_study(root: Path, runs: int = 30, hertz: float = 10.0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    runs_dir = root / "data" / "runs"

    reference = engagement(np.random.default_rng(999), 20.0, hertz)
    write_run(runs_dir / "run_1.csv", 1, *reference)
    write_run(runs_dir / "run_2.csv", 2, *engagement(rng, 20.0, hertz))                 # listed in exclude_runs
    write_run(runs_dir / "run_3.csv", 3, *engagement(rng, 20.0, 15.0))                  # wrong sampling rate

    for run_id in range(4, 4 + runs):
        write_run(runs_dir / f"run_{run_id}.csv", run_id, *engagement(rng, rng.uniform(8.0, 30.0), hertz))

    write_run(runs_dir / f"run_{4 + runs}.csv", 4 + runs, *reference)                    # second reference copy

    first = reference[1][0]
    (root / "simulator_config.yaml").write_text(yaml.safe_dump({"initial_conditions": {
        "pursuer_position": first[0:3].tolist(), "pursuer_velocity": first[3:6].tolist(),
        "evader_position": first[6:9].tolist(), "evader_velocity": first[9:12].tolist(),
    }}))

    config = {
        "paths": {"runs_dir": "data/runs", "splits": "data/runs/splits/splits.csv",
                  "simulator_config": "simulator_config.yaml", "cache": "cache/runs.npz", "output_dir": "outputs"},
        "data": {"hertz": hertz, "history_seconds": 2.0, "future_seconds": 3.0, "exclude_runs": [2]},
        "splits": {"seed": 1, "train": 0.6, "valid": 0.2, "test": 0.2},
        "model": {"modes": 3, "d_model": 32, "heads": 2, "encoder_layers": 1, "decoder_layers": 1, "dropout": 0.0},
        "training": {"device": "cpu", "seed": 3, "batch_size": 64, "max_epochs": 2, "samples_per_epoch": 512,
                     "learning_rate": 0.001, "weight_decay": 0.0, "warmup_steps": 5, "patience": 3,
                     "classification_weight": 1.0, "valid_stride": 5},
        "evaluation": {"stride": 5, "miss_threshold_m": 10.0, "near_pursuer_m": 800.0},
    }
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    return {"root": root, "config_path": config_path, "runs_dir": runs_dir}


@pytest.fixture
def study(tmp_path: Path) -> dict:
    return make_study(tmp_path)
