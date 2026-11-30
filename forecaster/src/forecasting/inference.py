"""
Running the trained model, the two physics baselines, and the scoring metrics.

The predictor only ever gets the last H+1 rows and the destination, never
anything after "now".
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .model import POSITION_SCALE, TrajectoryTransformer, features, to_world


@dataclass
class Forecast:
    trajectories: np.ndarray   # (B, K, F, 3) world metres, most likely first
    probabilities: np.ndarray  # (B, K), sums to 1, descending
    scales: np.ndarray         # (B, K, F, 3) Laplace scale in metres, evader-frame axes
    lead_times: np.ndarray     # (F,) seconds after the origin


class Predictor:
    def __init__(self, model: TrajectoryTransformer, history_steps: int, future_steps: int, dt: float,
                 device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.history_steps, self.future_steps, self.dt = history_steps, future_steps, dt

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "Predictor":
        checkpoint: dict = torch.load(path, map_location="cpu", weights_only=True)
        model = TrajectoryTransformer(checkpoint["history_steps"], checkpoint["future_steps"], checkpoint["dt"],
                                      **checkpoint["model"])
        model.load_state_dict(checkpoint["state_dict"])
        return cls(model, checkpoint["history_steps"], checkpoint["future_steps"], checkpoint["dt"], device)

    @torch.no_grad()
    def predict(self, history: np.ndarray, destination: np.ndarray, batch_size: int = 4096) -> Forecast:
        """Top-K forecasts, most likely first. Accepts one window (H+1, 12) or a batch (B, H+1, 12)."""
        history, destination = np.asarray(history, dtype=np.float32), np.asarray(destination, dtype=np.float32)

        if history.ndim == 2:
            history, destination = history[None], destination[None]

        if history.shape[1:] != (self.history_steps + 1, 12):
            raise ValueError(f"history must have shape (B, {self.history_steps + 1}, 12), got {history.shape}")

        parts: list[tuple] = []

        for start in range(0, len(history), batch_size):
            past = torch.as_tensor(history[start:start + batch_size], device=self.device)
            goal = torch.as_tensor(destination[start:start + batch_size], device=self.device)
            steps, goal_token, frame = features(past, goal)
            mean, scale, logits = self.model(steps, goal_token)
            world = to_world(mean, frame)
            probabilities = torch.softmax(logits, dim=-1)
            order = probabilities.argsort(dim=-1, descending=True)
            rows = torch.arange(len(order), device=self.device)[:, None]
            parts.append((world[rows, order].cpu().double().numpy(), probabilities[rows, order].cpu().double().numpy(),
                          (scale[rows, order] * POSITION_SCALE).cpu().double().numpy()))

        return Forecast(*(np.concatenate(values) for values in zip(*parts)),
                        lead_times=np.arange(1, self.future_steps + 1) * self.dt)


def constant_velocity(history: np.ndarray, future_steps: int, dt: float) -> np.ndarray:
    """Baseline: keep flying straight at the current velocity."""
    lead = np.arange(1, future_steps + 1) * dt
    return (history[:, -1, None, 0:3] + history[:, -1, None, 3:6] * lead[None, :, None])[:, None].astype(np.float64)


def constant_turn(history: np.ndarray, future_steps: int, dt: float, rate_window_s: float = 0.5) -> np.ndarray:
    """Baseline: keep turning at the rate seen over the last rate_window_s, same speed and climb."""
    history = history.astype(np.float64)
    lag = int(round(rate_window_s / dt))
    heading_now = np.arctan2(history[:, -1, 4], history[:, -1, 3])
    heading_then = np.arctan2(history[:, -1 - lag, 4], history[:, -1 - lag, 3])
    rate = np.angle(np.exp(1j * (heading_now - heading_then))) / (lag * dt)
    speed = np.hypot(history[:, -1, 3], history[:, -1, 4])
    lead = np.arange(1, future_steps + 1) * dt

    angle = heading_now[:, None] + rate[:, None] * lead[None]
    straight = np.abs(rate) < 1e-6
    safe = np.where(straight, 1.0, rate)[:, None]
    dx = np.where(straight[:, None], speed[:, None] * np.cos(heading_now)[:, None] * lead,
                  speed[:, None] / safe * (np.sin(angle) - np.sin(heading_now)[:, None]))
    dy = np.where(straight[:, None], speed[:, None] * np.sin(heading_now)[:, None] * lead,
                  -speed[:, None] / safe * (np.cos(angle) - np.cos(heading_now)[:, None]))
    dz = history[:, -1, 5][:, None] * lead[None]
    return (history[:, -1, None, 0:3] + np.stack([dx, dy, dz], axis=-1))[:, None]


def window_metrics(trajectories: np.ndarray, probabilities: np.ndarray, truth: np.ndarray, hertz: float) -> dict:
    """Per-window errors: best-of-K and top-1 ADE/FDE, how much probability the best mode got, error per second."""
    error = np.linalg.norm(trajectories - truth[:, None], axis=-1)       # (B, K, F)
    ade, fde = error.mean(axis=-1), error[..., -1]
    best = fde.argmin(axis=1)
    rows = np.arange(len(fde))
    top = probabilities.argmax(axis=1)
    seconds = {f"min_error_{s}s_m": error[..., int(round(s * hertz)) - 1].min(axis=1)
               for s in range(1, int(error.shape[-1] / hertz) + 1)}

    return {
        "min_ade_m": ade.min(axis=1),
        "min_fde_m": fde.min(axis=1),
        "top1_ade_m": ade[rows, top],
        "top1_fde_m": fde[rows, top],
        "best_mode_probability": probabilities[rows, best],
        "top_mode_is_best": (top == best).astype(float),
        "top_probability": probabilities[rows, top],
        **seconds,
    }


def summarize(metrics: dict, miss_threshold_m: float) -> dict:
    summary = {key: float(np.mean(values)) for key, values in metrics.items()}
    summary["miss_rate"] = float(np.mean(metrics["min_fde_m"] > miss_threshold_m))
    summary["brier_min_fde_m"] = float(np.mean(metrics["min_fde_m"] + (1 - metrics["best_mode_probability"]) ** 2))
    summary["median_min_fde_m"] = float(np.median(metrics["min_fde_m"]))
    summary["windows"] = int(len(metrics["min_fde_m"]))
    return summary
