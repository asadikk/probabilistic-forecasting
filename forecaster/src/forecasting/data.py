"""
Loading runs, splitting them, and cutting them into forecast windows.

A window at row k takes rows k-H..k as input and the evader's positions at
rows k+1..k+F as the target. Splits are done per run, before any windows are
made, so no test run leaks into training.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


EVADER: tuple[str, ...] = ("evader_x", "evader_y", "evader_z", "evader_vx", "evader_vy", "evader_vz")
PURSUER: tuple[str, ...] = ("pursuer_x", "pursuer_y", "pursuer_z", "pursuer_vx", "pursuer_vy", "pursuer_vz")
DESTINATION: tuple[str, ...] = ("destination_x", "destination_y", "destination_z")
STATE: tuple[str, ...] = EVADER + PURSUER   # column order of RunStore.states
SPLITS: tuple[str, ...] = ("train", "valid", "test")


def run_path(runs_dir: Path, run_id: int) -> Path:
    return Path(runs_dir) / f"run_{int(run_id)}.csv"


def list_run_ids(runs_dir: Path) -> list[int]:
    ids = [int(p.stem[4:]) for p in Path(runs_dir).glob("run_*.csv") if p.stem[4:].isdigit()]

    if not ids:
        raise FileNotFoundError(f"no run_<id>.csv files in {runs_dir}")

    return sorted(ids)


def configured_state(simulator_config: Path) -> np.ndarray:
    """Starting state from the simulator's config.yaml (evader, then pursuer)."""
    conditions: dict = yaml.safe_load(Path(simulator_config).read_text())["initial_conditions"]
    return np.concatenate([
        conditions["evader_position"], conditions["evader_velocity"],
        conditions["pursuer_position"], conditions["pursuer_velocity"],
    ]).astype(np.float64)


def assign_splits(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Shuffle the usable runs (seeded) and cut them into train/valid/test.

    Skipped: the hand-configured first run of each simulator call, anything in
    data.exclude_runs, duplicate starting states, and runs not sampled at
    data.hertz. Returns (splits, excluded), the latter with a reason per run.
    """
    paths, data = config["paths"], config["data"]
    reference: np.ndarray = configured_state(paths["simulator_config"])
    dt: float = 1.0 / float(data["hertz"])
    excluded: list[dict] = []
    listed: set[int] = {int(run_id) for run_id in data.get("exclude_runs", [])}
    seen: set[bytes] = set()
    pool: list[int] = []

    for run_id in list_run_ids(paths["runs_dir"]):
        if run_id in listed:
            excluded.append({"run_id": run_id, "reason": "listed in data.exclude_runs"})
            continue

        frame = pd.read_csv(run_path(paths["runs_dir"], run_id), usecols=["time", *STATE])
        first: np.ndarray = frame[list(STATE)].iloc[0].to_numpy(dtype=np.float64)
        intervals: np.ndarray = np.diff(frame["time"].to_numpy())

        if np.allclose(first, reference, rtol=0.0, atol=1e-6):
            excluded.append({"run_id": run_id, "reason": "configured reference initial conditions"})
        elif np.round(first, 6).tobytes() in seen:
            excluded.append({"run_id": run_id, "reason": "duplicate initial state"})
        elif intervals.size == 0 or np.max(np.abs(intervals - dt)) > 1e-6 * dt:
            excluded.append({"run_id": run_id, "reason": f"not sampled uniformly at {data['hertz']} Hz"})
        else:
            seen.add(np.round(first, 6).tobytes())
            pool.append(run_id)

    fractions: np.ndarray = np.array([float(config["splits"][name]) for name in SPLITS])

    if abs(fractions.sum() - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1")

    order: np.ndarray = np.asarray(pool)[np.random.default_rng(int(config["splits"]["seed"])).permutation(len(pool))]
    counts: np.ndarray = np.floor(fractions * len(pool)).astype(int)
    counts[0] += len(pool) - counts.sum()
    labels: list[str] = [name for name, count in zip(SPLITS, counts) for _ in range(count)]

    splits = pd.DataFrame({"run_id": order.astype(int), "split": labels}).sort_values("run_id").reset_index(drop=True)
    return splits, pd.DataFrame(excluded, columns=["run_id", "reason"])


def splits_digest(splits: pd.DataFrame) -> str:
    return hashlib.sha256(splits[["run_id", "split"]].to_csv(index=False).encode()).hexdigest()


def read_splits(config: dict) -> pd.DataFrame:
    path: Path = config["paths"]["splits"]

    if not path.is_file():
        raise FileNotFoundError(f"{path} not found, run prepare_data.py first")

    return pd.read_csv(path)


@dataclass
class RunStore:
    """Every run stacked into one array; run i owns rows offsets[i]:offsets[i+1]."""

    run_ids: np.ndarray      # (R,)
    splits: np.ndarray       # (R,) str
    offsets: np.ndarray      # (R + 1,)
    times: np.ndarray        # (N,) float64
    states: np.ndarray       # (N, 12) float32, STATE order
    destinations: np.ndarray # (R, 3) float32
    digest: str

    @property
    def row_run(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.run_ids)), np.diff(self.offsets))

    def origins(self, split: str, history: int, future: int, stride: int = 1) -> np.ndarray:
        """Row indices with a full history and a full future, for every run in `split`."""
        rows: list[np.ndarray] = []

        for index in np.flatnonzero(self.splits == split):
            start, stop = self.offsets[index], self.offsets[index + 1]
            rows.append(np.arange(start + history, stop - future, stride))

        return np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)

    def gather(self, origins: np.ndarray, history: int, future: int) -> dict:
        """Batch of windows: history (B, H+1, 12), destination (B, 3), future (B, F, 3)."""
        origins = np.asarray(origins, dtype=np.int64)
        past: np.ndarray = origins[:, None] + np.arange(-history, 1)[None, :]
        ahead: np.ndarray = origins[:, None] + np.arange(1, future + 1)[None, :]
        return {
            "history": self.states[past],
            "destination": self.destinations[self.row_run[origins]],
            "future": self.states[ahead][..., :3],
            "origin_time": self.times[origins],
            "run_id": self.run_ids[self.row_run[origins]],
        }


def build_store(config: dict, splits: pd.DataFrame) -> RunStore:
    times, states, destinations, offsets = [], [], [], [0]

    for run_id in splits["run_id"]:
        frame = pd.read_csv(run_path(config["paths"]["runs_dir"], run_id), usecols=["time", *STATE, *DESTINATION])
        times.append(frame["time"].to_numpy(dtype=np.float64))
        states.append(frame[list(STATE)].to_numpy(dtype=np.float32))
        destinations.append(frame[list(DESTINATION)].iloc[0].to_numpy(dtype=np.float32))
        offsets.append(offsets[-1] + len(frame))

    return RunStore(
        run_ids=splits["run_id"].to_numpy(dtype=np.int64),
        splits=splits["split"].to_numpy(dtype=str),
        offsets=np.asarray(offsets, dtype=np.int64),
        times=np.concatenate(times),
        states=np.concatenate(states),
        destinations=np.stack(destinations),
        digest=splits_digest(splits),
    )


def save_store(store: RunStore, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, run_ids=store.run_ids, splits=store.splits, offsets=store.offsets, times=store.times,
             states=store.states, destinations=store.destinations, digest=np.array(store.digest))


def load_store(config: dict) -> RunStore:
    """Load the cache, or rebuild it from the CSVs if it's missing or from an older split."""
    splits: pd.DataFrame = read_splits(config)
    path: Path = config["paths"]["cache"]

    if path.is_file():
        with np.load(path) as cached:
            if str(cached["digest"]) == splits_digest(splits):
                return RunStore(**{key: cached[key] for key in ("run_ids", "offsets", "times", "states", "destinations")},
                                splits=cached["splits"].astype(str), digest=str(cached["digest"]))

    store: RunStore = build_store(config, splits)
    save_store(store, path)
    return store
