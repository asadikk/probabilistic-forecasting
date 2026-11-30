"""The three main steps (prepare data, train, evaluate), used by both the scripts and the tests."""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import steps
from .data import assign_splits, build_store, load_store, read_splits, save_store, splits_digest
from .inference import Predictor, constant_turn, constant_velocity, summarize, window_metrics
from .model import POSITION_SCALE, build_model, count_parameters, features, resolve_device, to_local, winner_takes_all_loss


CHECKPOINT: str = "model.pt"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def prepare_data(config: dict, overwrite: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write splits.csv and the list of skipped runs, then build the training cache."""
    path: Path = config["paths"]["splits"]

    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")

    splits, excluded = assign_splits(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(path, index=False)
    config["paths"]["output_dir"].mkdir(parents=True, exist_ok=True)
    excluded.to_csv(config["paths"]["output_dir"] / "excluded_runs.csv", index=False)
    save_store(build_store(config, splits), config["paths"]["cache"])
    return splits, excluded


def batch_tensors(store, origins: np.ndarray, history: int, future: int, device: torch.device):
    window = store.gather(origins, history, future)
    past = torch.as_tensor(window["history"], device=device)
    goal = torch.as_tensor(window["destination"], device=device)
    truth = torch.as_tensor(window["future"], device=device)
    step_tokens, goal_token, frame = features(past, goal)
    return step_tokens, goal_token, to_local(truth, frame)


@torch.no_grad()
def validate(model, store, origins: np.ndarray, history: int, future: int, device, batch_size: int,
             classification_weight: float) -> dict:
    model.eval()
    totals = {"loss": 0.0, "min_ade_m": 0.0, "min_fde_m": 0.0}

    for start in range(0, len(origins), batch_size):
        chunk = origins[start:start + batch_size]
        step_tokens, goal_token, target = batch_tensors(store, chunk, history, future, device)
        mean, scale, logits = model(step_tokens, goal_token)
        loss, _ = winner_takes_all_loss(mean, scale, logits, target, classification_weight)
        error = (mean - target[:, None]).norm(dim=-1) * POSITION_SCALE
        totals["loss"] += float(loss) * len(chunk)
        totals["min_ade_m"] += float(error.mean(dim=-1).min(dim=1).values.sum())
        totals["min_fde_m"] += float(error[..., -1].min(dim=1).values.sum())

    return {key: value / len(origins) for key, value in totals.items()}


def train(config: dict, log=print) -> dict:
    """Train with early stopping; the best epoch on validation loss is saved to model.pt."""
    settings: dict = config["training"]
    history, future = steps(config)
    dt: float = 1.0 / float(config["data"]["hertz"])
    store = load_store(config)
    device: torch.device = resolve_device(settings["device"])
    output: Path = config["paths"]["output_dir"]
    output.mkdir(parents=True, exist_ok=True)

    seed: int = int(settings["seed"])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_origins = store.origins("train", history, future)
    valid_origins = store.origins("valid", history, future, int(settings["valid_stride"]))
    model = build_model(config["model"], history, future, dt).to(device)
    log(f"device {device}, {count_parameters(model):,} parameters, "
        f"{len(train_origins):,} train origins, {len(valid_origins):,} validation windows")

    batch_size, samples = int(settings["batch_size"]), int(settings["samples_per_epoch"])
    steps_per_epoch: int = math.ceil(min(samples, len(train_origins)) / batch_size)
    total_steps: int = steps_per_epoch * int(settings["max_epochs"])
    warmup: int = int(settings["warmup_steps"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]),
                                  weight_decay=float(settings["weight_decay"]))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup) * (
        0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps))))
    weight: float = float(settings["classification_weight"])

    best_loss, best_epoch, stale, records = math.inf, 0, 0, []

    for epoch in range(1, int(settings["max_epochs"]) + 1):
        started = time.time()
        model.train()
        drawn = rng.choice(train_origins, size=min(samples, len(train_origins)), replace=False)
        running = {"loss": 0.0, "nll": 0.0, "classification": 0.0}

        for start in range(0, len(drawn), batch_size):
            step_tokens, goal_token, target = batch_tensors(store, drawn[start:start + batch_size], history, future, device)
            loss, parts = winner_takes_all_loss(*model(step_tokens, goal_token), target, weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            running["loss"] += float(loss.detach())
            running["nll"] += parts["nll"]
            running["classification"] += parts["classification"]

        record = {"epoch": epoch, **{f"train_{key}": value / steps_per_epoch for key, value in running.items()}}
        record.update({f"valid_{key}": value for key, value in validate(
            model, store, valid_origins, history, future, device, 2 * batch_size, weight).items()})
        record["learning_rate"] = schedule.get_last_lr()[0]
        record["seconds"] = time.time() - started
        records.append(record)
        log(f"epoch {epoch:3d}  train {record['train_loss']:.4f}  valid {record['valid_loss']:.4f}  "
            f"minADE {record['valid_min_ade_m']:.2f} m  minFDE {record['valid_min_fde_m']:.2f} m  "
            f"({record['seconds']:.0f} s)")

        if record["valid_loss"] < best_loss - 1e-4:
            best_loss, best_epoch, stale = record["valid_loss"], epoch, 0
            torch.save({
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "model": dict(config["model"]),
                "history_steps": history, "future_steps": future, "dt": dt,
                "splits_digest": store.digest, "epoch": epoch,
                "valid": {key: value for key, value in record.items() if key.startswith("valid_")},
                "torch_version": str(torch.__version__),
            }, output / CHECKPOINT)
        else:
            stale += 1

            if stale >= int(settings["patience"]):
                log(f"early stopping, best epoch {best_epoch}")
                break

    pd.DataFrame(records).to_csv(output / "training_log.csv", index=False)
    summary = {"best_epoch": best_epoch, "best_valid_loss": best_loss, "device": str(device),
               "parameters": count_parameters(model), "train_origins": int(len(train_origins)),
               **{key: value for key, value in records[best_epoch - 1].items() if key.startswith("valid_")}}
    write_json(output / "training_summary.json", summary)
    return summary


def evaluate(config: dict, chunk: int = 20000, log=print) -> pd.DataFrame:
    """
    Score the model and both baselines on the test runs.

    Results are also split into "pursuer near" and "pursuer far", since the
    near case (evader actively dodging) is the one that actually matters.
    """
    history, future = steps(config)
    hertz: float = float(config["data"]["hertz"])
    dt: float = 1.0 / hertz
    store = load_store(config)
    output: Path = config["paths"]["output_dir"]
    checkpoint = torch.load(output / CHECKPOINT, map_location="cpu", weights_only=True)

    if checkpoint["splits_digest"] != splits_digest(read_splits(config)):
        raise ValueError("the checkpoint was trained on a different split; retrain first")   # avoids testing on training runs

    predictor = Predictor.load(output / CHECKPOINT, resolve_device(config["training"]["device"]))
    origins = store.origins("test", history, future, int(config["evaluation"]["stride"]))
    collected: dict[str, dict[str, list]] = {"transformer_top3": {}, "constant_velocity": {}, "constant_turn": {}}
    near_flags: list[np.ndarray] = []

    for start in range(0, len(origins), chunk):
        window = store.gather(origins[start:start + chunk], history, future)
        truth = window["future"].astype(np.float64)
        forecast = predictor.predict(window["history"], window["destination"])
        single = np.ones((len(truth), 1))
        candidates = {
            "transformer_top3": (forecast.trajectories, forecast.probabilities),
            "constant_velocity": (constant_velocity(window["history"], future, dt), single),
            "constant_turn": (constant_turn(window["history"], future, dt), single),
        }

        for name, (trajectories, probabilities) in candidates.items():
            for key, values in window_metrics(trajectories, probabilities, truth, hertz).items():
                collected[name].setdefault(key, []).append(values)

        last = window["history"][:, -1]
        near_flags.append(np.linalg.norm(last[:, 6:9] - last[:, 0:3], axis=1) < float(config["evaluation"]["near_pursuer_m"]))
        log(f"evaluated {min(start + chunk, len(origins)):,} / {len(origins):,} test windows")

    near = np.concatenate(near_flags)
    rows: list[dict] = []
    calibration: pd.DataFrame | None = None

    for name, parts in collected.items():
        metrics = {key: np.concatenate(values) for key, values in parts.items()}

        for regime, mask in (("all", np.ones_like(near)), ("pursuer_near", near), ("pursuer_far", ~near)):
            if mask.any():
                rows.append({"model": name, "regime": regime, **summarize(
                    {key: values[mask] for key, values in metrics.items()}, float(config["evaluation"]["miss_threshold_m"]))})

        if name == "transformer_top3":
            bins = pd.cut(metrics["top_probability"], [1 / 3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], include_lowest=True)
            calibration = pd.DataFrame({"bin": bins, "p": metrics["top_probability"], "hit": metrics["top_mode_is_best"]}) \
                .groupby("bin", observed=True).agg(windows=("p", "size"), mean_top_probability=("p", "mean"),
                                                   top_mode_was_closest=("hit", "mean")).reset_index()

    summary = pd.DataFrame(rows)
    evaluation = output / "evaluation"
    evaluation.mkdir(parents=True, exist_ok=True)
    summary.to_csv(evaluation / "summary.csv", index=False)
    calibration.to_csv(evaluation / "probability_calibration.csv", index=False)
    write_json(evaluation / "summary.json", {
        "test_runs": int((store.splits == "test").sum()), "test_windows": int(len(origins)),
        "pursuer_near_windows": int(near.sum()), "checkpoint_epoch": int(checkpoint["epoch"]),
        "results": rows,
    })
    plot_error_by_horizon(summary, evaluation / "error_by_horizon.png")
    return summary


def plot_error_by_horizon(summary: pd.DataFrame, path: Path) -> None:
    """Error vs. seconds ahead for the model and the baselines, one panel per regime."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8})
    regimes = ["all", "pursuer_near", "pursuer_far"]
    titles = {"all": "All test windows", "pursuer_near": "Pursuer near (evasion)", "pursuer_far": "Pursuer far"}
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
    columns = [column for column in summary.columns if column.startswith("min_error_")]
    seconds = [int(column.split("_")[2][:-1]) for column in columns]
    styles = {"transformer_top3": ("#257de0", "-", "o", "Transformer, best of top 3"),
              "constant_turn": ("#00b894", "--", "^", "Constant turn"),
              "constant_velocity": ("#f47230", ":", "s", "Constant velocity")}

    for axis, regime in zip(axes, regimes):
        part = summary[summary["regime"] == regime].set_index("model")

        for model, (color, style, marker, label) in styles.items():
            if model in part.index:
                axis.plot(seconds, part.loc[model, columns].to_numpy(dtype=float), color=color, linestyle=style,
                          marker=marker, linewidth=2, markersize=6, label=label)

        if "transformer_top3" in part.index:
            top1 = part.loc["transformer_top3", "top1_fde_m"]
            axis.scatter([seconds[-1]], [top1], color="#257de0", marker="x", s=50, zorder=3, label="Transformer, most likely (3 s)")

        axis.set_title(titles[regime])
        axis.set_xticks(seconds)
        axis.set_xlabel("Seconds ahead")
        axis.grid(axis="y", color="#e6e6e6", linewidth=0.6)

    axes[0].set_ylabel("Position error (m)")
    axes[0].legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
